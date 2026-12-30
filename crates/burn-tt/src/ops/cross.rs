//! `float_cross`: Flex's own composition of resident primitives.
//!
//! Three slices of each operand along `dim`, six products, three differences, a concatenation. The
//! rounding is the device's (`SFPMAD` mul and add, not fused, denormals flushed).

use super::*;

/// The cross product of two tensors along `dim`, which has size 3 in both.
pub fn float_cross(lhs: TtTensor, rhs: TtTensor, dim: usize) -> TtTensor {
    let (a, b) = (lhs.shape().to_vec(), rhs.shape().to_vec());
    let refuse = |why: &str| -> ! {
        fail(
            "float_cross",
            format_args!(
                "{why}: lhs=({}), rhs=({}), dim={dim}",
                context(&lhs),
                context(&rhs)
            ),
        )
    };
    if lhs.dtype() != DType::F32 || rhs.dtype() != DType::F32 {
        refuse("only F32 operands are supported");
    }
    if a.len() != b.len() || dim >= a.len() || a[dim] != 3 || b[dim] != 3 {
        refuse("both operands need one rank and size 3 along dim");
    }
    if (0..a.len()).any(|d| d != dim && a[d] != b[d] && a[d] != 1 && b[d] != 1) {
        refuse("the other axes must broadcast");
    }
    if lhs.device != rhs.device {
        refuse("operands are on different devices");
    }
    type B = TtBackend;
    let part = |t: &TtTensor, i: usize| {
        let slices: Vec<_> = (0..a.len())
            .map(|d| {
                if d == dim {
                    burn_backend::Slice::new(i as isize, Some(i as isize + 1), 1)
                } else {
                    burn_backend::Slice::full()
                }
            })
            .collect();
        <B as FloatTensorOps<B>>::float_slice(t.clone(), &slices)
    };
    let mul =
        |x: &TtTensor, y: &TtTensor| <B as FloatTensorOps<B>>::float_mul(x.clone(), y.clone());
    let sub = |x: TtTensor, y: TtTensor| <B as FloatTensorOps<B>>::float_sub(x, y);
    let (a0, a1, a2) = (part(&lhs, 0), part(&lhs, 1), part(&lhs, 2));
    let (b0, b1, b2) = (part(&rhs, 0), part(&rhs, 1), part(&rhs, 2));
    // c = a x b: c0 = a1*b2 - a2*b1, c1 = a2*b0 - a0*b2, c2 = a0*b1 - a1*b0.
    let c0 = sub(mul(&a1, &b2), mul(&a2, &b1));
    let c1 = sub(mul(&a2, &b0), mul(&a0, &b2));
    let c2 = sub(mul(&a0, &b1), mul(&a1, &b0));
    <B as FloatTensorOps<B>>::float_cat(vec![c0, c1, c2], dim)
}
