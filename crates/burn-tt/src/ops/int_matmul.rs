//! `int_matmul`, a composition of resident primitives.
//!
//! `[.., M, K] x [.., K, N]` is an `I32` product `[.., M, K, N]` summed over `K`. Wrapping `i32`
//! multiplication and addition are associative and commutative, so the result is exact modulo 2^32
//! in whatever order the reduction folds. Nothing goes through `f32`. The intermediate is bounded
//! by [`MAX_PRODUCTS`] elements; above it the op fails naming the shapes.

use super::index::restack;
use super::*;

/// The most elements of the broadcast product `batch * M * K * N` (each operand copy and the
/// product are that large, in GDDR; the host holds their address lists).
const MAX_PRODUCTS: usize = 1 << 22;

/// Integer matrix product, exact modulo 2^32.
pub fn int_matmul(lhs: TtTensor, rhs: TtTensor) -> TtTensor {
    let (l, r) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let refuse = |why: &str| -> ! {
        fail(
            "int_matmul",
            format_args!("{why}: lhs=({}), rhs=({})", context(&lhs), context(&rhs)),
        )
    };
    if lhs.dtype() != DType::I32 || rhs.dtype() != DType::I32 {
        refuse("only I32 operands are supported");
    }
    if l.len() < 2 || l.len() != r.len() || lhs.device != rhs.device {
        refuse("operands need one rank >= 2 on one device");
    }
    if !lhs.is_storable() || !rhs.is_storable() || !crate::server::supports_dram(lhs.device) {
        refuse("operands must be resident-storable with GDDR");
    }
    let rank = l.len();
    let (m, k, n) = (l[rank - 2], l[rank - 1], r[rank - 1]);
    if r[rank - 2] != k {
        refuse("inner dimensions differ");
    }
    if l.contains(&0) || r.contains(&0) {
        refuse("empty operands are not supported");
    }
    let mut batch = Vec::new();
    for d in 0..rank - 2 {
        match (l[d], r[d]) {
            (a, b) if a == b || b == 1 => batch.push(a),
            (1, b) => batch.push(b),
            _ => refuse("batch axes do not broadcast"),
        }
    }
    let batches: usize = batch.iter().product();
    let total = batches
        .checked_mul(m)
        .and_then(|x| x.checked_mul(k))
        .and_then(|x| x.checked_mul(n));
    if total.is_none_or(|t| t > MAX_PRODUCTS) {
        fail(
            "int_matmul",
            format_args!(
                "the broadcast product batch*M*K*N = {batches}*{m}*{k}*{n} exceeds the \
                 {MAX_PRODUCTS}-element budget; split the operands: lhs=({}), rhs=({})",
                context(&lhs),
                context(&rhs)
            ),
        );
    }
    // The flat batch of the operand that broadcasts into each output batch.
    let operand_batch = |dims: &[usize]| -> Vec<usize> {
        (0..batches)
            .map(|mut flat| {
                let mut at = 0;
                let mut stride = 1;
                for d in (0..batch.len()).rev() {
                    let coordinate = flat % batch[d];
                    flat /= batch[d];
                    if dims[d] != 1 {
                        at += coordinate * stride;
                    }
                    stride *= dims[d];
                }
                at
            })
            .collect()
    };
    let (lb, rb) = (operand_batch(&l[..rank - 2]), operand_batch(&r[..rank - 2]));
    let mut a_sources = Vec::with_capacity(batches * m * k * n);
    let mut b_sources = Vec::with_capacity(batches * m * k * n);
    for b in 0..batches {
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    a_sources.push((0, lb[b] * m * k + i * k + p));
                    b_sources.push((0, rb[b] * k * n + p * n + j));
                }
            }
        }
    }
    let mut wide = batch.clone();
    wide.extend([m, k, n]);
    let a = mapped_native(&[&lhs], a_sources, wide.clone());
    let b = mapped_native(&[&rhs], b_sources, wide);
    let product = crate::ops::int::int_mul(a, b);
    let summed = crate::ops::int::int_sum_dim(product, batch.len() + 1);
    let mut shape = batch;
    shape.extend([m, n]);
    restack(&summed, shape)
}
