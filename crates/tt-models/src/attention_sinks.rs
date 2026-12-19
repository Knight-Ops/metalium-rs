//! Attention with an additive bias and sink logits, for any model: a per-row, per-position bias
//! on the scores (a relative-position bias, ALiBi) and a sink logit a query row, a softmax term with
//! no value (attention sinks). On the card a decode step's rows run as one op
//! (`burn_tt::attention_sinks`); elsewhere, and where the op does not take the shapes, the same
//! composition in Burn's ops.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};

/// `softmax([scale q K^T + bias, masked; sink]) V`, the sink's column dropped: `q` `[b, h, t, d]`,
/// `k`/`v` `[b, kv, l, d]`/`[b, kv, l, dv]` (`h` a multiple of `kv`: query head `i` reads key/value
/// head `i / (h / kv)`), `mask` `[1, 1, t, l]` (`true` not attended), `bias` `[b, h, t, l]`,
/// `sink` `[b, h, t, 1]`. The result is `[b, h, t, dv]`, F32. In this order, unclamped:
///
/// ```text
/// s = q K^T * scale + bias, masked to -inf;  top = max_pair(max_dim(s), sink)
/// e = exp(s - top);  (e / (sum(e) + exp(sink - top))) V
/// ```
///
/// A decode step's rows (`t` 1) on the card are one op, bit for bit this composition: each key/value
/// head's query rows folded into one job (`burn_tt::attention_sinks`), keys and values read as they
/// lie (a BF16 cache's widened values, bit for bit).
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
) -> Tensor<B, 4> {
    let [b, h, t, d] = q.dims();
    let [_, kv, l, _] = k.dims();
    let dv = v.dims()[3];
    let groups = h / kv;
    if t == 1 && mask.dims() == [1, 1, 1, l] {
        let fold = |x: Tensor<B, 4>, c: usize| x.reshape([b, kv, groups, c]);
        if let Some(out) = burn_tt::attention_sinks(
            &fold(q.clone(), d),
            &k,
            &v,
            &mask,
            &fold(bias.clone(), l),
            &fold(sink.clone(), 1),
            scale,
        ) {
            return out.reshape([b, h, t, dv]);
        }
    }
    let repeat = |x: Tensor<B, 4>| crate::llama::repeat_kv(x.cast(DType::F32), groups);
    let (k, v) = (repeat(k), repeat(v));
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
    let scores = scores.mask_fill(mask.expand([b, h, t, l]), f32::NEG_INFINITY);
    let top = scores.clone().max_dim(3).max_pair(sink.clone());
    let e = (scores - top.clone().expand([b, h, t, l])).exp();
    let denom = e.clone().sum_dim(3) + (sink - top).exp();
    (e / denom.expand([b, h, t, l])).matmul(v)
}

/// The most positions [`attention_sinks_by_length`] attends as one softmax ([`attention_sinks`]):
/// the largest power of two the decode step's one op reaches (`tt_kernels::attention::fits_with`
/// at Inkling's 3 rows a key/value head, `head_dim` 128: 800 positions with a BF16 cache, 544 with
/// F32), so every step bucket up to it keeps today's arithmetic. Past it, the keys are cut in
/// [`flash_block`]s ([`attention_sinks_flash`]).
pub const FLASH_PAST: usize = 512;

/// Attention with sinks as the shape decides (slice 8, ADR 0006's amendment): over at most
/// [`FLASH_PAST`] positions one softmax, today's arithmetic bit for bit ([`attention_sinks`]);
/// over more, flash-style blocks ([`attention_sinks_flash`]). Fixed by `l`, never by the backend or
/// the units, so every backend computes the same arithmetic for a shape. Operands as
/// [`attention_sinks`]'.
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks_by_length<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
) -> Tensor<B, 4> {
    if k.dims()[2] <= FLASH_PAST {
        attention_sinks(q, k, v, mask, bias, sink, scale)
    } else {
        attention_sinks_flash(q, k, v, mask, bias, sink, scale)
    }
}

/// The block a flash-style attention with sinks cuts its keys into where they allow it:
/// [`flash_block`]'s largest.
pub const FLASH_BLOCK: usize = 256;

/// The block a flash-style attention with sinks cuts its keys into ([`attention_sinks_flash`]):
/// [`FLASH_BLOCK`] positions, or, where the keys are fewer or it does not divide them, the largest
/// power of two that divides them, at most [`FLASH_BLOCK`]. Fixed by the shape, never by the units
/// (ADR 0006). A length it does not divide cuts in smaller blocks (8,320 positions in 65 of 128):
/// a decoder that attends so says [`FLASH_BLOCK`] in
/// `generate::FixedShapeDecoder::length_block`, and a traced generation's lengths are rounded up
/// to it.
pub fn flash_block(l: usize) -> usize {
    assert!(l > 0, "attention over no keys");
    (1usize << l.trailing_zeros()).min(FLASH_BLOCK)
}

/// [`attention_sinks`]' attention in flash-style blocks (ADR 0006's performance contract; the
/// slice 8 record, `docs/plans/inkling-codesign-loop/slice-8-attention.md`): the keys in blocks of
/// [`flash_block`] positions, each block's own maximum, exponentials, sum and product with its
/// values, then the blocks combined with the sink, in block order:
///
/// ```text
/// per block b:  s_b = q K_b^T * scale + bias_b, masked to -inf
///               m_b = max(max_dim(s_b), -f32::MAX);  p_b = exp(s_b - m_b)
///               l_b = sum(p_b);  o_b = p_b V_b
/// combine:      top = max_pair(max over b (m_b), sink);  w_b = exp(m_b - top)
///               out = (sum over b (w_b o_b)) / (sum over b (w_b l_b) + exp(sink - top))
/// ```
///
/// The sums over `b` are sums over rows (the blocks a tensor's rows), so they run in block order
/// from `+0.0`, one block at a time (`tt_kernels::sfpu::reduce`'s rule over rows). A block every key
/// of which is masked for a row has `m_b = -f32::MAX`, so `w_b`, `l_b` and `o_b` are `0` there and
/// it changes nothing: such a block may be left out. Operands as [`attention_sinks`]'.
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks_flash<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
) -> Tensor<B, 4> {
    flash(q, k, v, mask, bias, sink, scale, None)
}

/// The blocks of a sliding window ([`attention_sinks_window`]): `n` blocks of `block` positions,
/// the first the one holding position `positions[0] - (window - 1)` (at least 0), moved back so
/// that all `n` lie in the `bound` blocks; `None` where they would be every block. They hold every
/// position a query at `positions[0]..positions[0] + t` sees. `[1, n]`, I32, made on the device.
pub fn window_blocks<B: Backend>(
    positions: &Tensor<B, 1, Int>,
    window: usize,
    l: usize,
) -> Option<Tensor<B, 2, Int>> {
    let [t] = positions.dims();
    let block = flash_block(l);
    let (n, bound) = ((window - 1 + t).div_ceil(block) + 1, l / block);
    if n >= bound || n > 32 {
        return None;
    }
    let device = positions.device();
    let first = positions
        .clone()
        .narrow(0, 0, 1)
        .sub_scalar(window as i64 - 1)
        .clamp_min(0)
        .div_scalar(block as i64)
        .clamp_max((bound - n) as i64);
    Some((first.expand([n]) + Tensor::<B, 1, Int>::arange(0..n as i64, &device)).reshape([1, n]))
}

/// A sliding window's blocks and their positions where [`attention_sinks_by_length`] runs
/// flash-style over `l` keys and the window is fewer blocks than all ([`window_blocks`],
/// [`block_positions`]); `None` otherwise.
pub fn flash_window<B: Backend>(
    positions: &Tensor<B, 1, Int>,
    window: usize,
    l: usize,
) -> Option<(Tensor<B, 2, Int>, Tensor<B, 1, Int>)> {
    if l <= FLASH_PAST {
        return None;
    }
    let blocks = window_blocks(positions, window, l)?;
    let keys = block_positions(&blocks, flash_block(l));
    Some((blocks, keys))
}

/// [`attention_sinks_flash`] over the blocks `blocks` (from [`window_blocks`]) alone: `k` and `v`
/// as there (every position, `l` of them), `mask` and `bias` `n block` columns wide, block `j`'s at
/// `j block` (each its own positions'). Every other block must be masked for every row: it would
/// add exactly zero, so the result is [`attention_sinks_flash`]'s over all `l`, bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn attention_sinks_window<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
    blocks: Tensor<B, 2, Int>,
) -> Tensor<B, 4> {
    flash(q, k, v, mask, bias, sink, scale, Some(blocks))
}

/// The positions of `blocks`' blocks of `block`, in order: `[n block]`.
pub fn block_positions<B: Backend>(blocks: &Tensor<B, 2, Int>, block: usize) -> Tensor<B, 1, Int> {
    let n = blocks.dims()[1];
    let device = blocks.device();
    (blocks
        .clone()
        .reshape([n, 1])
        .mul_scalar(block as i64)
        .expand([n, block])
        + Tensor::<B, 1, Int>::arange(0..block as i64, &device)
            .reshape([1, block])
            .expand([n, block]))
    .reshape([n * block])
}

#[allow(clippy::too_many_arguments)]
fn flash<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    mask: Tensor<B, 4, Bool>,
    bias: Tensor<B, 4>,
    sink: Tensor<B, 4>,
    scale: f64,
    blocks: Option<Tensor<B, 2, Int>>,
) -> Tensor<B, 4> {
    let [b, h, t, d] = q.dims();
    let [_, kv, lk, _] = k.dims();
    let dv = v.dims()[3];
    let groups = h / kv;
    let block = flash_block(lk);
    let nb = blocks.as_ref().map_or(lk / block, |x| x.dims()[1]);
    let (l, bh) = (nb * block, b * h);
    // The block part: one op on the card (each key/value head's query rows folded), or composed.
    let folded = burn_tt::attention_partials(
        &q.clone().reshape([b, kv, groups * t, d]),
        &k,
        &v,
        &mask,
        &bias.clone().reshape([b, kv, groups * t, l]),
        blocks.as_ref(),
        scale,
        block,
        t,
    );
    let [o, m, lb] = match folded {
        Some(parts) => parts,
        None => {
            // The chosen blocks' keys and values, in order.
            let (k, v) = match &blocks {
                Some(x) => {
                    let at = block_positions(x, block);
                    (k.select(2, at.clone()), v.select(2, at))
                }
                None => (k, v),
            };
            let repeat = |x: Tensor<B, 4>| crate::llama::repeat_kv(x.cast(DType::F32), groups);
            let (k, v) = (repeat(k), repeat(v));
            // The scores masked as they lie, `[b, h, t, l]`, then in blocks: `[b h, nb, t, block]`
            // (each score the same product of a query row and a key whichever way it is cut).
            let s = q.matmul(k.swap_dims(2, 3)).mul_scalar(scale) + bias;
            let s = s.mask_fill(mask.expand([b, h, t, l]), f32::NEG_INFINITY);
            let s = s.reshape([bh, t, nb, block]).swap_dims(1, 2);
            let vb = v.reshape([bh, nb, block, dv]);
            let m = s.clone().max_dim(3).clamp_min(-f32::MAX);
            let p = (s - m.clone().expand([bh, nb, t, block])).exp();
            let lb = p.clone().sum_dim(3);
            [p.matmul(vb), m, lb]
        }
    };
    // The combine over the blocks as they lie, `[b h, nb, t, _]` (slice 10, S10.2): block `j`'s
    // slice `[b h, 1, t, _]` of each part, folded in block order. Every op works on whole tiles;
    // swapping the blocks into rows first (`[b h, t, nb, _]`) made each part a native repack, a
    // fifth of a full-attention visit's trace entries at 32-row chunks. The same running maximum,
    // weights and sums, block by block in order.
    let sink = sink.reshape([bh, 1, t, 1]);
    let slice = |x: &Tensor<B, 4>, j: usize| x.clone().narrow(1, j, 1);
    let top = (1..nb)
        .fold(slice(&m, 0), |a, j| a.max_pair(slice(&m, j)))
        .max_pair(sink.clone());
    let w: Vec<Tensor<B, 4>> = (0..nb)
        .map(|j| (slice(&m, j) - top.clone()).exp())
        .collect();
    let den = (1..nb).fold(w[0].clone() * slice(&lb, 0), |a, j| {
        a + w[j].clone() * slice(&lb, j)
    }) + (sink - top.clone()).exp();
    let part = |j: usize| w[j].clone().expand([bh, 1, t, dv]) * slice(&o, j);
    let o = (1..nb).fold(part(0), |a, j| a + part(j));
    (o / den.expand([bh, 1, t, dv])).reshape([b, h, t, dv])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use burn_flex::{Flex, FlexDevice};

    /// A deterministic stream in `[-1, 1)`.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    struct Case {
        h: usize,
        kv: usize,
        t: usize,
        d: usize,
        l: usize,
        scale: f32,
        /// Row `r`'s keys it sees: `lo(r)..=hi(r)`.
        window: fn(usize) -> (usize, usize),
    }

    /// The flash composition on burn-flex against the exact attention (f64, from the same F32
    /// operands) within a bound derived from its F32 roundings. Each output is `sum_j a_j v_j`,
    /// `a_j = e_j / D`, `e_j = exp(s_j - top)`, `D = sum_j e_j + exp(sink - top)`. Each `e_j` is
    /// computed as `w_b p_j`, a relative error at most `eps_j`:
    /// - the score's own rounding, `sigma_j = (d + 3) u (scale sum_i |q_i k_i| + |bias_j|)` (the dot
    ///   product's `gamma_d`, the scale's and the bias's roundings), and the top's, `sigma_top`
    ///   (the largest `sigma` among the row's seen keys: the top is one of them, or the exact sink);
    /// - the two subtractions' roundings, `u |s_j - m_b|` and `u |m_b - top|` (an exponent's absolute
    ///   error is its value's relative one);
    /// - two `exp`s at most 1 ulp each, `4u`.
    ///
    /// The products `p V`, the combine's products and sums and the division add at most
    /// `(block + nb + 4) u` relative to `sum_j a_j |v_j|`. Numerator and denominator each carry
    /// `eps_max`, so `|out - exact| <= (2 eps_max + (block + nb + 4) u) sum_j a_j |v_j|`.
    fn check(case: &Case, seed: u64) {
        let Case {
            h,
            kv,
            t,
            d,
            l,
            scale,
            window,
        } = *case;
        let dev = FlexDevice;
        let (q, k) = (values(h * t * d, seed), values(kv * l * d, seed + 1));
        let v = values(kv * l * d, seed + 2);
        let bias: Vec<f32> = values(h * t * l, seed + 3)
            .iter()
            .map(|x| 4.0 * x)
            .collect();
        let sink: Vec<f32> = values(h * t, seed + 4).iter().map(|x| 3.0 * x).collect();
        let masked = |r: usize, j: usize| {
            let (lo, hi) = window(r);
            j < lo || j > hi
        };
        let mask: Vec<bool> = (0..t)
            .flat_map(|r| (0..l).map(move |j| masked(r, j)))
            .collect();
        let f = |x: &[f32], s: [usize; 4]| {
            Tensor::<Flex, 4>::from_data(TensorData::new(x.to_vec(), s), &dev)
        };
        let got = attention_sinks_flash(
            f(&q, [1, h, t, d]),
            f(&k, [1, kv, l, d]),
            f(&v, [1, kv, l, d]),
            Tensor::<Flex, 4, Bool>::from_data(TensorData::new(mask, [1, 1, t, l]), &dev),
            f(&bias, [1, h, t, l]),
            f(&sink, [1, h, t, 1]),
            scale as f64,
        )
        .into_data()
        .to_vec::<f32>()
        .unwrap();
        assert!(got.iter().all(|x| x.is_finite()), "a non-finite output");
        let u = f64::from(f32::EPSILON) / 2.0;
        let block = flash_block(l);
        let nb = l / block;
        for hh in 0..h {
            let g = hh / (h / kv);
            for r in 0..t {
                let qi = &q[(hh * t + r) * d..][..d];
                let seen: Vec<usize> = (0..l).filter(|&j| !masked(r, j)).collect();
                let (s, sigma): (Vec<f64>, Vec<f64>) = (0..l)
                    .map(|j| {
                        let kj = &k[(g * l + j) * d..][..d];
                        let dot: f64 = (0..d).map(|i| f64::from(qi[i]) * f64::from(kj[i])).sum();
                        let mag: f64 = (0..d)
                            .map(|i| (f64::from(qi[i]) * f64::from(kj[i])).abs())
                            .sum();
                        let b = f64::from(bias[(hh * t + r) * l + j]);
                        let sc = f64::from(scale);
                        (
                            dot * sc + b,
                            (d as f64 + 3.0) * u * (sc.abs() * mag + b.abs()),
                        )
                    })
                    .unzip();
                let sk = f64::from(sink[hh * t + r]);
                let top = seen.iter().map(|&j| s[j]).fold(sk, f64::max);
                let sigma_top = seen.iter().map(|&j| sigma[j]).fold(0.0, f64::max);
                let mb = |j: usize| {
                    let b0 = j / block * block;
                    (b0..b0 + block)
                        .filter(|&i| !masked(r, i))
                        .map(|i| s[i])
                        .fold(f64::NEG_INFINITY, f64::max)
                };
                let mut eps = sigma_top + u * (sk - top).abs() + 2.0 * u;
                for &j in &seen {
                    let e = sigma[j]
                        + sigma_top
                        + u * ((s[j] - mb(j)).abs() + (mb(j) - top).abs())
                        + 4.0 * u;
                    eps = eps.max(e);
                }
                let den: f64 =
                    seen.iter().map(|&j| (s[j] - top).exp()).sum::<f64>() + (sk - top).exp();
                for c in 0..d {
                    let vj = |j: usize| f64::from(v[(g * l + j) * d + c]);
                    let exact: f64 = seen
                        .iter()
                        .map(|&j| (s[j] - top).exp() * vj(j))
                        .sum::<f64>()
                        / den;
                    let mag: f64 = seen
                        .iter()
                        .map(|&j| (s[j] - top).exp() * vj(j).abs())
                        .sum::<f64>()
                        / den;
                    let bound = (2.0 * eps + (block + nb + 4) as f64 * u) * mag;
                    // The bound must be able to fail: a ten-thousandth of the output's scale.
                    assert!(
                        bound <= 1e-4 * mag,
                        "a bound too loose to mean anything: {bound}"
                    );
                    let out = f64::from(got[(hh * t + r) * d + c]);
                    assert!(
                        (out - exact).abs() <= bound,
                        "head {hh} row {r} col {c}: {out} against {exact}, bound {bound}"
                    );
                }
            }
        }
    }

    #[test]
    fn flash_blocks_are_the_attention_within_their_roundings() {
        let all = |_| (0, usize::MAX);
        // A decode step over 1,024 keys (four blocks), its key past half masked (a cache's later
        // positions), and a sliding window that leaves whole blocks out (`m_b` clamped, no NaN).
        let past = |_| (0, 600);
        let sliding = |_| (700, 950);
        for (window, seed) in [
            (all as fn(usize) -> (usize, usize), 1),
            (past, 2),
            (sliding, 3),
        ] {
            let case = Case {
                h: 6,
                kv: 2,
                t: 1,
                d: 32,
                l: 1024,
                scale: 0.18,
                window,
            };
            check(&case, seed);
        }
        // One block (64 keys), and a chunk of 8 rows over 512 keys, each row its own causal end.
        check(
            &Case {
                h: 4,
                kv: 2,
                t: 1,
                d: 32,
                l: 64,
                scale: 0.18,
                window: all,
            },
            4,
        );
        let causal = |r| (0, 300 + r);
        check(
            &Case {
                h: 3,
                kv: 1,
                t: 8,
                d: 32,
                l: 512,
                scale: 0.18,
                window: causal,
            },
            5,
        );
        // No key seen at all: the sink alone, a zero row.
        let none = |_| (1, 0);
        check(
            &Case {
                h: 2,
                kv: 1,
                t: 1,
                d: 32,
                l: 256,
                scale: 0.18,
                window: none,
            },
            6,
        );
    }

    #[test]
    fn flash_block_is_fixed_by_the_shape() {
        assert_eq!(flash_block(4096), 256);
        assert_eq!(flash_block(256), 256);
        assert_eq!(flash_block(64), 64);
        assert_eq!(flash_block(4160), 64);
    }

    /// A sliding window's attention over its blocks alone ([`attention_sinks_window`]) is the
    /// attention over every block bit for bit, for windows at the start, the middle and the end of
    /// the keys and queries one or several; and a window wider than the blocks it reads is not (the
    /// negative control: a block it left out was not masked).
    #[test]
    fn a_window_s_blocks_alone_are_every_block_s_attention_bit_for_bit() {
        let dev = FlexDevice;
        let (h, kv, d, l, window) = (4, 2, 32, 1024, 300);
        let f =
            |x: Vec<f32>, s: [usize; 4]| Tensor::<Flex, 4>::from_data(TensorData::new(x, s), &dev);
        let run = |t: usize, p0: usize, seen: usize, seed: u64| {
            let q = f(values(h * t * d, seed), [1, h, t, d]);
            let k = f(values(kv * l * d, seed + 1), [1, kv, l, d]);
            let v = f(values(kv * l * d, seed + 2), [1, kv, l, d]);
            let bias = f(values(h * t * l, seed + 3), [1, h, t, l]).mul_scalar(4.0);
            let sink = f(values(h * t, seed + 4), [1, h, t, 1]).mul_scalar(3.0);
            // Row `r` (position `p0 + r`) sees `p0 + r - (seen - 1) ..= p0 + r`.
            let mask: Vec<bool> = (0..t)
                .flat_map(|r| (0..l).map(move |j| j > p0 + r || j + seen <= p0 + r))
                .collect();
            let mask =
                Tensor::<Flex, 4, Bool>::from_data(TensorData::new(mask, [1, 1, t, l]), &dev);
            let positions = Tensor::<Flex, 1, Int>::arange(p0 as i64..(p0 + t) as i64, &dev);
            let blocks = window_blocks(&positions, window, l).expect("fewer blocks than all");
            let at = block_positions(&blocks, flash_block(l));
            let all = attention_sinks_flash(
                q.clone(),
                k.clone(),
                v.clone(),
                mask.clone(),
                bias.clone(),
                sink.clone(),
                0.125,
            );
            let some = attention_sinks_window(
                q,
                k,
                v,
                mask.select(3, at.clone()),
                bias.select(3, at),
                sink,
                0.125,
                blocks,
            );
            (all.into_data(), some.into_data())
        };
        for (t, p0) in [
            (1, 0),
            (1, 299),
            (1, 300),
            (1, 700),
            (1, 1023),
            (3, 0),
            (3, 511),
            (3, 1021),
        ] {
            let (all, some) = run(t, p0, window, p0 as u64);
            assert_eq!(all, some, "{t} rows from {p0}");
        }
        // Seeing 900 back from 1,000 (from 101) reads block 0 too; the window's blocks are 1..4.
        let (all, some) = run(1, 1000, 900, 7);
        assert_ne!(all, some, "a window wider than its blocks");
    }

    #[test]
    fn a_window_s_blocks_are_where_its_positions_are() {
        let dev = FlexDevice;
        let at = |p0: i64, t: i64, window, l| {
            let p = Tensor::<Flex, 1, Int>::arange(p0..p0 + t, &dev);
            window_blocks(&p, window, l).map(|b| b.into_data().to_vec::<i32>().unwrap())
        };
        // 1,024 back, 256-position blocks: five, from the block of `p - 1023`.
        assert_eq!(at(0, 1, 1024, 4096), Some(vec![0, 1, 2, 3, 4]));
        assert_eq!(at(1500, 1, 1024, 4096), Some(vec![1, 2, 3, 4, 5]));
        assert_eq!(at(4095, 1, 1024, 4096), Some(vec![11, 12, 13, 14, 15]));
        // A chunk of 32 from 2,000: `977..2032`, blocks 3..8.
        assert_eq!(at(2000, 32, 1024, 4096), Some(vec![3, 4, 5, 6, 7, 8]));
        // Every block: no window.
        assert_eq!(at(0, 1, 1024, 1024), None);
    }
}
