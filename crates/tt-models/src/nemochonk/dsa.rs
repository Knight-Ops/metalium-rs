//! DSA (sparse) attention and its indexer, `kernel-specs.md` §7.3 and §4: query
//! heads of `head_dim` over `n_kv_heads` KV heads, no RoPE (`nope`), softmax
//! restricted to the indexer-selected keys. The indexer scores keys by
//! `sum_h w_h * relu(q_h . k_j)` with `w_h = (weights_proj[h] . x) / sqrt(head_dim * heads)`.

use burn::tensor::activation::softmax;
use burn::tensor::backend::Backend;
use burn::tensor::{s, Int, Tensor, TensorData};

use super::kv_page::KvPager;
use super::ops::{layer_norm, project};
use super::runtime::Runtime;

/// The pager's backend, type-erased so a state can hold a file-backed (tests, ttsim)
/// or an io_uring-backed (silicon) pager alike.
pub type DynPager = KvPager<Box<dyn mflashkv::BlockBackend + Send>>;

/// A resident tensor's F32 values as little-endian bytes, bit for bit.
pub fn tensor_f32_bytes<B: Backend>(t: &Tensor<B, 2>) -> Vec<u8> {
    t.clone()
        .into_data()
        .to_vec::<f32>()
        .expect("our own F32 tensor data")
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect()
}

/// Bytes from [`tensor_f32_bytes`] back as an F32 `[rows, cols]` tensor, bit for bit.
pub fn upload_f32<B: Backend>(
    bytes: Vec<u8>,
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let v: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("a 4-byte chunk")))
        .collect();
    assert_eq!(v.len(), rows * cols);
    Tensor::from_data(TensorData::new(v, [rows, cols]), device)
}

/// DSA attention projections, F32 `[out, in]`, dequantized from FP8-block at load.
#[derive(Debug, Clone)]
pub struct AttnW<B: Backend> {
    pub wq: Tensor<B, 2>, // [n_heads * head_dim, dim]
    pub wk: Tensor<B, 2>, // [n_kv_heads * head_dim, dim]
    pub wv: Tensor<B, 2>, // [n_kv_heads * head_dim, dim]
    pub wo: Tensor<B, 2>, // [dim, n_heads * head_dim]
}

/// The DSA indexer: `wq_b` is FP8-block, `wk`/`weights_proj` plain BF16, the norms biased.
#[derive(Debug, Clone)]
pub struct IndexerW<B: Backend> {
    pub wq_b: Tensor<B, 2>,         // [dsa_heads * dsa_head_dim, dim]
    pub wk: Tensor<B, 2>,           // [dsa_head_dim, dim]
    pub weights_proj: Tensor<B, 2>, // [dsa_heads, dim]
    pub q_norm: Tensor<B, 1>,       // [dim]
    pub q_norm_bias: Tensor<B, 1>,  // [dim]
    pub k_norm: Tensor<B, 1>,       // [dsa_head_dim]
    pub k_norm_bias: Tensor<B, 1>,  // [dsa_head_dim]
}

/// KV cache of one attention slot: a fixed `[max_pos, 2 * kv_dim]` buffer whose first
/// `len` rows are written, rows `[K | V]`, F32 (§7.9). Fixed capacity keeps a step's
/// shapes constant at every position, so the step can be traced and replayed; the
/// rows past `len` are never read before a step at their position overwrites them.
#[derive(Clone)]
pub struct AttnState<B: Backend> {
    pub kv: Tensor<B, 2>,
    len: usize,
    /// NVMe-paged history (`nemochonk::kv_page`): when `Some`, rows go to the pager
    /// instead of the fixed buffer, and reads assemble from it (contexts beyond GDDR).
    /// Shared on clone (speculative snapshots): pages are read-modify-write, so a
    /// restored state's re-appends overwrite the aborted branch exactly.
    pager: Option<std::sync::Arc<std::sync::Mutex<DynPager>>>,
}

impl<B: Backend> std::fmt::Debug for AttnState<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttnState")
            .field("kv", &self.kv.dims())
            .field("len", &self.len)
            .field("paged", &self.pager.is_some())
            .finish()
    }
}

/// Indexer key cache: fixed `[max_pos, dsa_head_dim]`, first `len` rows written —
/// or, when `pager` is set, an NVMe-paged history.
#[derive(Clone)]
pub struct IndexerState<B: Backend> {
    pub keys: Tensor<B, 2>,
    len: usize,
    pager: Option<std::sync::Arc<std::sync::Mutex<DynPager>>>,
}

impl<B: Backend> std::fmt::Debug for IndexerState<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexerState")
            .field("keys", &self.keys.dims())
            .field("len", &self.len)
            .field("paged", &self.pager.is_some())
            .finish()
    }
}

impl<B: Backend> AttnState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self::with_capacity(rt, rt.max_pos, device)
    }
    /// A cache of `capacity` positions (`capacity <= rt.max_pos`).
    pub fn with_capacity(rt: &Runtime, capacity: usize, device: &B::Device) -> Self {
        assert!(capacity <= rt.max_pos);
        Self {
            kv: Tensor::zeros([capacity, 2 * rt.n_kv_heads * rt.head_dim], device),
            len: 0,
            pager: None,
        }
    }
    /// A paged state: rows live in `pager` (NVMe), not in a GDDR buffer; the fixed
    /// buffer is an unused placeholder so the non-paged paths keep their shape.
    pub fn paged(rt: &Runtime, pager: DynPager, device: &B::Device) -> Self {
        let len = pager.len();
        Self {
            kv: Tensor::zeros([1, 2 * rt.n_kv_heads * rt.head_dim], device),
            len,
            pager: Some(std::sync::Arc::new(std::sync::Mutex::new(pager))),
        }
    }
    /// The pager, when this state is paged.
    pub fn pager(&self) -> Option<&std::sync::Arc<std::sync::Mutex<DynPager>>> {
        self.pager.as_ref()
    }
    /// Rows written so far.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The written prefix: `[len, 2 * kv_dim]`.
    pub fn rows(&self) -> Tensor<B, 2> {
        let kv_dim = self.kv.dims()[1] / 2;
        self.kv.clone().slice([0..self.len, 0..2 * kv_dim])
    }
    /// Write `row` (`[1, 2 * kv_dim]`) at position `pos` and advance `len` to `pos + 1`.
    /// In a paged state the row goes to the pager (host-staged NVMe write-through).
    pub fn write_row(&mut self, pos: usize, row: Tensor<B, 2>, device: &B::Device) {
        if let Some(pager) = &self.pager {
            pager
                .lock()
                .expect("the pager mutex is not poisoned")
                .append(pos, &tensor_f32_bytes(&row))
                .expect("the KV page write-through failed");
            self.len = pos + 1;
            return;
        }
        assert!(
            pos < self.kv.dims()[0],
            "position {pos} past the cache's capacity"
        );
        let old = std::mem::replace(&mut self.kv, Tensor::zeros([0, row.dims()[1]], device));
        let cols = row.dims()[1];
        self.kv = old.slice_assign([pos..pos + 1, 0..cols], row);
        self.len = pos + 1;
    }

    /// Write `row` at the device-resident position `pos` (`[1, 1]` I32) in the fixed buffer:
    /// the card-side row scatter for a traced step whose position is a trace input (ADR 0011).
    /// The state must not be paged.
    pub fn write_row_at(&mut self, pos: &Tensor<B, 2, Int>, row: Tensor<B, 2>) {
        assert!(
            self.pager.is_none(),
            "a traced KV write needs the fixed KV buffer"
        );
        self.kv = burn_tt::write_rows(self.kv.clone(), pos, row);
        self.len = self.kv.dims()[0];
    }
    /// The written prefix as one tensor: in a paged state, assembled from the pager
    /// (one batch prefetch of the missing pages) and uploaded; else a slice of the
    /// fixed buffer.
    pub fn rows_assembled(&mut self, read_len: usize, device: &B::Device) -> Tensor<B, 2> {
        if let Some(pager) = &self.pager {
            let buf = pager
                .lock()
                .expect("the pager mutex is not poisoned")
                .read_all(read_len)
                .expect("the KV page read failed");
            return upload_f32(buf, read_len, self.kv.dims()[1], device);
        }
        self.rows()
    }
    /// A state over an existing buffer holding `len` rows (for the traced decoder, which
    /// keeps the state as trace-owned tensors).
    pub fn from_buffer(kv: Tensor<B, 2>, len: usize) -> Self {
        Self {
            kv,
            len,
            pager: None,
        }
    }
    /// Drop every row after `pos` (speculative rewind).
    pub fn truncate(&mut self, pos: usize, _kv_dim: usize) {
        assert!(pos <= self.len);
        if let Some(pager) = &self.pager {
            pager
                .lock()
                .expect("the pager mutex is not poisoned")
                .truncate(pos);
        }
        self.len = pos;
    }
}

impl<B: Backend> IndexerState<B> {
    pub fn new(rt: &Runtime, device: &B::Device) -> Self {
        Self::with_capacity(rt, rt.max_pos, device)
    }
    /// A cache of `capacity` positions (`capacity <= rt.max_pos`).
    pub fn with_capacity(rt: &Runtime, capacity: usize, device: &B::Device) -> Self {
        assert!(capacity <= rt.max_pos);
        Self {
            keys: Tensor::zeros([capacity, rt.dsa_head_dim], device),
            len: 0,
            pager: None,
        }
    }
    /// A paged state: keys live in `pager` (NVMe), not in a GDDR buffer.
    pub fn paged(rt: &Runtime, pager: DynPager, device: &B::Device) -> Self {
        let len = pager.len();
        Self {
            keys: Tensor::zeros([1, rt.dsa_head_dim], device),
            len,
            pager: Some(std::sync::Arc::new(std::sync::Mutex::new(pager))),
        }
    }
    /// Rows written so far.
    pub fn len(&self) -> usize {
        self.len
    }
    /// Whether no row has been written.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// The written prefix: `[len, dsa_head_dim]`.
    pub fn rows(&self) -> Tensor<B, 2> {
        let d = self.keys.dims()[1];
        self.keys.clone().slice([0..self.len, 0..d])
    }
    /// Write `key` (`[1, dsa_head_dim]`) at position `pos`, advance `len` to `pos + 1`,
    /// and return the keys `select` scores over: the written prefix. In a paged state
    /// that prefix is assembled from the pager (one batch prefetch) and uploaded.
    pub fn write_and_rows(
        &mut self,
        pos: usize,
        key: Tensor<B, 2>,
        read_len: usize,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        if let Some(pager) = &self.pager {
            let mut pager = pager.lock().expect("the pager mutex is not poisoned");
            pager
                .append(pos, &tensor_f32_bytes(&key))
                .expect("the indexer page write-through failed");
            self.len = pos + 1;
            let buf = pager
                .read_all(read_len)
                .expect("the indexer page read failed");
            drop(pager);
            return upload_f32(buf, read_len, self.keys.dims()[1], device);
        }
        self.write_row(pos, key, device);
        self.rows()
    }
    /// Write `key` (`[1, dsa_head_dim]`) at position `pos` and advance `len` to `pos + 1`.
    pub fn write_row(&mut self, pos: usize, key: Tensor<B, 2>, device: &B::Device) {
        assert!(
            pos < self.keys.dims()[0],
            "position {pos} past the cache's capacity"
        );
        let old = std::mem::replace(&mut self.keys, Tensor::zeros([0, key.dims()[1]], device));
        let cols = key.dims()[1];
        self.keys = old.slice_assign([pos..pos + 1, 0..cols], key);
        self.len = pos + 1;
    }

    /// Write `key` at the device-resident position `pos` (`[1, 1]` I32) in the fixed key
    /// buffer and return the written buffer (the full capacity) for a traced step's indexer
    /// selection. The state must not be paged.
    pub fn write_and_rows_at(
        &mut self,
        pos: &Tensor<B, 2, Int>,
        key: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        assert!(
            self.pager.is_none(),
            "a traced indexer step needs the fixed key buffer"
        );
        self.keys = burn_tt::write_rows(self.keys.clone(), pos, key);
        self.len = self.keys.dims()[0];
        self.keys.clone()
    }
    /// A state over an existing buffer holding `len` rows.
    pub fn from_buffer(keys: Tensor<B, 2>, len: usize) -> Self {
        Self {
            keys,
            len,
            pager: None,
        }
    }
    /// Drop every key after `pos` (speculative rewind).
    pub fn truncate(&mut self, pos: usize, _head_dim: usize) {
        assert!(pos <= self.len);
        if let Some(pager) = &self.pager {
            pager
                .lock()
                .expect("the pager mutex is not poisoned")
                .truncate(pos);
        }
        self.len = pos;
    }
}

impl<B: Backend> AttnW<B> {
    /// One token: its KV row written at `pos`, attention reading rows `0..read_len`
    /// (`pos < read_len`). `x: [1, dim]`; `sel`: the selected key positions, or `None`
    /// for dense causal (every `0..read_len`).
    pub fn forward(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        st: &mut AttnState<B>,
        pos: usize,
        read_len: usize,
        sel: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 2> {
        let hd = rt.head_dim;
        let nh = rt.n_heads;
        let nkv = rt.n_kv_heads;
        let kv_dim = nkv * hd;
        let q = project(x.clone(), &self.wq); // [1, nh*hd]
        let k = project(x.clone(), &self.wk); // [1, kv_dim]
        let v = project(x.clone(), &self.wv);
        let kv_row = Tensor::cat(vec![k, v], 1); // [1, 2*kv_dim]
        let (all_k, all_v) = if st.pager.is_some() {
            // Paged: the row goes through the host to NVMe, and the rows attention reads
            // are assembled from the pager (selected ones, or all, for a dense read).
            st.write_row(pos, kv_row, &x.device());
            let mut pager = st
                .pager
                .as_ref()
                .expect("a paged state has a pager")
                .lock()
                .expect("the pager mutex is not poisoned");
            let buf = match sel {
                Some(sel) => {
                    let pos_v: Vec<usize> = sel
                        .clone()
                        .into_data()
                        .convert::<i64>()
                        .to_vec::<i64>()
                        .expect("the selected positions are I32")
                        .into_iter()
                        .map(|i| i as usize)
                        .collect();
                    pager.read_rows(&pos_v).expect("the KV page read failed")
                }
                None => pager.read_all(read_len).expect("the KV page read failed"),
            };
            let n = buf.len() / (2 * kv_dim * 4);
            drop(pager);
            let all = upload_f32(buf, n, 2 * kv_dim, &x.device());
            (
                all.clone().slice([0..n, 0..kv_dim]),
                all.slice([0..n, kv_dim..2 * kv_dim]),
            )
        } else {
            st.write_row(pos, kv_row, &x.device()); // writes row `pos` of the fixed buffer
            assert!(read_len > pos && read_len <= st.kv.dims()[0]);
            (
                st.kv.clone().slice([0..read_len, 0..kv_dim]), // [read_len, kv_dim]
                st.kv.clone().slice([0..read_len, kv_dim..2 * kv_dim]),
            )
        };
        // Gather the selected rows when a selection is given. A paged state assembled
        // exactly the selected rows already, in selection order, so there is nothing
        // left to gather.
        let (ks, vs) = match sel {
            Some(sel) if st.pager.is_none() => {
                let idx = sel.clone().unsqueeze_dim::<2>(1).repeat_dim(1, kv_dim); // [count, kv_dim]
                (all_k.gather(0, idx.clone()), all_v.gather(0, idx))
            }
            _ => (all_k, all_v),
        };

        let scale = (hd as f32).sqrt().recip();
        let group = nh / nkv;
        let device = x.device();
        let ctx = if nkv == 1 {
            // Every head shares the one KV head: one product for all heads' scores and
            // one for the context — the per-head loop below is `nh` products and
            // slice/assigns instead of two (the real model's `n_kv_heads` is 1).
            let q2 = q.clone().reshape([nh, hd]); // [nh, hd]
            let scores = q2.matmul(ks.clone().transpose()) * scale; // [nh, count]
            let p = softmax(scores, 1); // [nh, count]
            p.matmul(vs.clone()).reshape([1, nh * hd]) // [1, nh*hd]
        } else {
            let mut ctx = Tensor::zeros([1, nh * hd], &device);
            for h in 0..nh {
                let kvh = h / group;
                let qh = q.clone().slice([0..1, h * hd..(h + 1) * hd]); // [1, hd]
                let ksh = ks.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]); // [count, hd]
                let scores = ksh.matmul(qh.transpose()) * scale; // [count, 1]
                let p = softmax(scores, 0); // [count, 1]
                let vh = vs.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]); // [count, hd]
                let c = p.transpose().matmul(vh); // [1, hd]
                ctx = ctx.slice_assign([0..1, h * hd..(h + 1) * hd], c);
            }
            ctx
        };
        project(ctx, &self.wo)
    }

    /// [`AttnW::forward`] for a traced step with a runtime position: the KV row is written at
    /// the device position `pos` (`[1, 1]` I32), attention reads `capacity` rows of the fixed
    /// buffer, and `valid` (`[1, capacity]` F32: 0 for positions below the sequence length,
    /// a large negative value after) masks the rows past the current length before the
    /// softmax. `sel` (when
    /// given) indexes within `0..capacity`. Requires a fixed (non-paged) [`AttnState`].
    pub fn forward_at(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        st: &mut AttnState<B>,
        step: &super::model::TraceStep<B>,
        sel: Option<&Tensor<B, 1, Int>>,
    ) -> Tensor<B, 2> {
        let (pos, capacity, valid) = (&step.pos, step.capacity, &step.valid);
        let hd = rt.head_dim;
        let nh = rt.n_heads;
        let nkv = rt.n_kv_heads;
        let kv_dim = nkv * hd;
        assert!(
            st.pager.is_none(),
            "a traced attention step uses the fixed KV buffer"
        );
        assert!(
            capacity <= st.kv.dims()[0],
            "attention capacity {capacity} exceeds the KV buffer {}",
            st.kv.dims()[0]
        );
        let q = project(x.clone(), &self.wq);
        let k = project(x.clone(), &self.wk);
        let v = project(x.clone(), &self.wv);
        let kv_row = Tensor::cat(vec![k, v], 1);
        st.write_row_at(pos, kv_row);
        let all_k = st.kv.clone().slice([0..capacity, 0..kv_dim]);
        let all_v = st.kv.clone().slice([0..capacity, kv_dim..2 * kv_dim]);
        let (ks, vs, mask) = match sel {
            Some(sel) => {
                let idx = sel.clone().unsqueeze_dim::<2>(1).repeat_dim(1, kv_dim);
                let ks = all_k.gather(0, idx.clone());
                let vs = all_v.gather(0, idx);
                let mask = valid
                    .clone()
                    .squeeze_dim::<1>(0)
                    .select(0, sel.clone())
                    .unsqueeze::<2>(); // [1, count]
                (ks, vs, mask)
            }
            None => (all_k, all_v, valid.clone()),
        };
        let scale = (hd as f32).sqrt().recip();
        let group = nh / nkv;
        let device = x.device();
        let ctx = if nkv == 1 {
            let q2 = q.clone().reshape([nh, hd]);
            let scores = q2.matmul(ks.clone().transpose()) * scale; // [nh, count]
            let p = softmax(scores + mask, 1);
            p.matmul(vs.clone()).reshape([1, nh * hd])
        } else {
            let mut ctx = Tensor::zeros([1, nh * hd], &device);
            for h in 0..nh {
                let kvh = h / group;
                let qh = q.clone().slice([0..1, h * hd..(h + 1) * hd]);
                let ksh = ks.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]);
                let scores = ksh.matmul(qh.transpose()) * scale; // [count, 1]
                let p = softmax(scores + mask.clone().transpose(), 0);
                let vh = vs.clone().slice(s![.., kvh * hd..(kvh + 1) * hd]);
                let c = p.transpose().matmul(vh);
                ctx = ctx.slice_assign([0..1, h * hd..(h + 1) * hd], c);
            }
            ctx
        };
        project(ctx, &self.wo)
    }
}

impl<B: Backend> IndexerW<B> {
    /// The indexer key of one token from the (mixer-normed) input: LayerNorm(wk @ x).
    pub fn key(&self, rt: &Runtime, x: &Tensor<B, 2>) -> Tensor<B, 1> {
        let raw = project(x.clone(), &self.wk); // [1, dsa_head_dim]
        layer_norm(raw, &self.k_norm, &self.k_norm_bias, rt.dsa_eps).squeeze_dim::<1>(0)
    }

    /// Append the current token's key to `keys` and select the `min(topk, pos+1)`
    /// best positions. The score is `sum_h w_h * relu(q_h . k_j)`; burn's topk is
    /// deterministic, and both the main path and the MTP draft call this same
    /// function, so a selection is consistent across the two.
    pub fn select(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        keys: &Tensor<B, 2>,
        pos: usize,
    ) -> Tensor<B, 1, Int> {
        let h = rt.dsa_heads;
        let n = rt.dsa_head_dim;
        let xn = layer_norm(x.clone(), &self.q_norm, &self.q_norm_bias, rt.dsa_eps); // [1, dim]
        let q = project(xn, &self.wq_b).reshape([h, n]); // [h, n]
                                                         // w[h] = (weights_proj[h] . x) / sqrt(head_dim * heads), from the un-layer-normed x
        let wts = project(x.clone(), &self.weights_proj) * ((n * h) as f32).sqrt().recip(); // [1, h]
        let d = q.matmul(keys.clone().transpose()); // [h, pos+1]
        let score = wts.matmul(d.clamp_min(0.0)); // [1, pos+1]: score[j] = sum_h wts[h] * relu(q_h . k_j)
        let count = rt.dsa_topk.min(pos + 1);
        let (_vals, idx) = score.squeeze_dim::<1>(0).topk_with_indices(count, 0);
        idx
    }

    /// [`IndexerW::select`] for a traced step: `keys` holds `capacity` rows of the fixed key
    /// buffer and `valid` (`[1, capacity]` F32) is added to the scores (0 for positions below
    /// the sequence length, a large negative value after), so masked positions are never
    /// chosen ahead of valid ones. Returns `min(topk, capacity)` indices into `0..capacity`.
    pub fn select_at(
        &self,
        rt: &Runtime,
        x: &Tensor<B, 2>,
        keys: &Tensor<B, 2>,
        valid: &Tensor<B, 2>,
    ) -> Tensor<B, 1, Int> {
        let h = rt.dsa_heads;
        let n = rt.dsa_head_dim;
        let xn = layer_norm(x.clone(), &self.q_norm, &self.q_norm_bias, rt.dsa_eps);
        let q = project(xn, &self.wq_b).reshape([h, n]);
        let wts = project(x.clone(), &self.weights_proj) * ((n * h) as f32).sqrt().recip();
        let d = q.matmul(keys.clone().transpose()); // [h, capacity]
        let score = wts.matmul(d.clamp_min(0.0)) + valid.clone(); // [1, capacity]
        let count = rt.dsa_topk.min(keys.dims()[0]);
        let (_vals, idx) = score.squeeze_dim::<1>(0).topk_with_indices(count, 0);
        idx
    }
}

/// A synthetic attention for tests.
pub fn random_attn<B: Backend>(rt: &Runtime, device: &B::Device) -> AttnW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    AttnW {
        wq: Tensor::random([rt.n_heads * rt.head_dim, rt.dim], n, device),
        wk: Tensor::random([rt.n_kv_heads * rt.head_dim, rt.dim], n, device),
        wv: Tensor::random([rt.n_kv_heads * rt.head_dim, rt.dim], n, device),
        wo: Tensor::random([rt.dim, rt.n_heads * rt.head_dim], n, device),
    }
}

/// A synthetic indexer for tests.
pub fn random_indexer<B: Backend>(rt: &Runtime, device: &B::Device) -> IndexerW<B> {
    use burn::tensor::Distribution;
    let n = Distribution::Normal(0.0, 0.02_f64);
    IndexerW {
        wq_b: Tensor::random([rt.dsa_heads * rt.dsa_head_dim, rt.dim], n, device),
        wk: Tensor::random([rt.dsa_head_dim, rt.dim], n, device),
        weights_proj: Tensor::random([rt.dsa_heads, rt.dim], n, device),
        q_norm: Tensor::random([rt.dim], n, device),
        q_norm_bias: Tensor::random([rt.dim], n, device),
        k_norm: Tensor::random([rt.dsa_head_dim], n, device),
        k_norm_bias: Tensor::random([rt.dsa_head_dim], n, device),
    }
}

/// Load the DSA attention (FP8-block projections) and indexer from the checkpoint
/// at tensor slot `layer` (`layers.{layer}.` prefix) — pass the `mtp_layers.0.`
/// prefix for the MTP block.
pub fn load_attn<B: Backend>(
    ckpt: &super::weights::Checkpoint,
    prefix: &str,
    device: &B::Device,
) -> Result<(AttnW<B>, IndexerW<B>), super::CheckpointError> {
    let p = format!("{prefix}attention.");
    let fp8 = |name: &str| -> Result<Tensor<B, 2>, super::CheckpointError> {
        let d = ckpt.fp8_dequant(
            &format!("{p}{name}.weight"),
            &format!("{p}{name}.qscale_weight"),
        )?;
        Ok(Tensor::from_data(d, device))
    };
    let plain = |name: &str| -> Result<Tensor<B, 2>, super::CheckpointError> {
        Ok(Tensor::from_data(
            ckpt.tensor_f32(&format!("{p}{name}"))?,
            device,
        ))
    };
    let f1 = |name: &str| -> Result<Tensor<B, 1>, super::CheckpointError> {
        let d = ckpt.tensor_f32(&format!("{p}{name}"))?;
        let n = d.shape.dims::<1>()[0];
        Ok(Tensor::<B, 1>::from_data(d, device).reshape([n]))
    };
    let iw = IndexerW {
        wq_b: fp8("indexer.wq_b")?,
        wk: plain("indexer.wk.weight")?,
        weights_proj: plain("indexer.weights_proj.weight")?,
        q_norm: f1("indexer.q_input_norm.weight")?,
        q_norm_bias: f1("indexer.q_input_norm.bias")?,
        k_norm: f1("indexer.k_norm.weight")?,
        k_norm_bias: f1("indexer.k_norm.bias")?,
    };
    Ok((
        AttnW {
            wq: fp8("wq")?,
            wk: fp8("wk")?,
            wv: fp8("wv")?,
            wo: fp8("wo")?,
        },
        iw,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::model::{plan_for_test, tiny_probe_params};
    use burn::tensor::Distribution;
    use burn_flex::{Flex, FlexDevice};

    type B = Flex;

    fn tiny_rt() -> Runtime {
        let p = tiny_probe_params();
        let plan = plan_for_test(&p.hybrid_layer_pattern);
        Runtime::from_params(&p, &plan).unwrap()
    }

    fn kv_file(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "nemochonk-dsa-paged-{tag}-{}.kv",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&p);
        let mut s = p.clone().into_os_string();
        s.push(".rows");
        let _ = std::fs::remove_file(std::path::PathBuf::from(s));
        p
    }

    /// The same attention over the same inputs, once with the fixed GDDR buffer and
    /// once with the KV history paged through NVMe: the outputs must be bit-identical,
    /// for a selected (DSA) read and a dense read alike.
    #[test]
    fn paged_kv_matches_the_fixed_buffer_bit_for_bit() {
        let rt = tiny_rt();
        let dev = FlexDevice;
        let aw = random_attn::<B>(&rt, &dev);
        let iw = random_indexer::<B>(&rt, &dev);
        let n = Distribution::Normal(0.0, 0.5_f64);
        let xs: Vec<Tensor<B, 2>> = (0..9)
            .map(|_| Tensor::random([1, rt.dim], n, &dev))
            .collect();

        for dense in [false, true] {
            let mut plain = AttnState::<B>::with_capacity(&rt, rt.max_pos, &dev);
            let mut idx_plain = IndexerState::<B>::with_capacity(&rt, rt.max_pos, &dev);
            let kv_path = kv_file(if dense { "dense" } else { "sel" });
            let idx_path = kv_file(if dense { "dense-idx" } else { "sel-idx" });
            let mut paged = AttnState::<B>::paged(
                &rt,
                crate::nemochonk::kv_page::KvPager::create_file(
                    &kv_path,
                    2 * rt.n_kv_heads * rt.head_dim,
                    8,
                )
                .unwrap()
                .into_boxed(),
                &dev,
            );
            let mut idx_paged = IndexerState::<B>::paged(
                &rt,
                crate::nemochonk::kv_page::KvPager::create_file(&idx_path, rt.dsa_head_dim, 8)
                    .unwrap()
                    .into_boxed(),
                &dev,
            );

            for (pos, x) in xs.iter().enumerate() {
                let read_len = pos + 1;
                let sel = if dense {
                    None
                } else {
                    let key = iw.key(&rt, x);
                    let keys = idx_plain.write_and_rows(pos, key.unsqueeze::<2>(), read_len, &dev);
                    Some(iw.select(&rt, x, &keys, read_len - 1))
                };
                let want = aw.forward(&rt, x, &mut plain, pos, read_len, sel.as_ref());
                let sel_paged = if dense {
                    None
                } else {
                    let key = iw.key(&rt, x);
                    let keys = idx_paged.write_and_rows(pos, key.unsqueeze::<2>(), read_len, &dev);
                    Some(iw.select(&rt, x, &keys, read_len - 1))
                };
                let got = aw.forward(&rt, x, &mut paged, pos, read_len, sel_paged.as_ref());
                let (wv, gv) = (
                    want.clone().into_data().to_vec::<f32>().unwrap(),
                    got.clone().into_data().to_vec::<f32>().unwrap(),
                );
                assert_eq!(wv, gv, "dense={dense} pos={pos}: paged KV diverged");
            }
            let _ = std::fs::remove_file(&kv_path);
            let _ = std::fs::remove_file(&idx_path);
        }
    }
}
