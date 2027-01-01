//! A product with a transposed `B` stored BFP8, BFP4 or BFP2: the mover reads each of its tiles whole from its own
//! slot, as it lies (`record::GatherFlags::B_UNPACK_TRANSPOSE`), and the kernel's unpacker decodes each face and transposes
//! it on its way into `SrcA` (`Haloize_mode`). Before it only FP32 and BF16 ones were read so (`step201`, `step272`), and
//! the backward pass of a frozen BFP8 weight widened it first, every step.
//!
//! The claims, every one bit for bit against the same product with `B` widened to FP32 (exactly) and transposed by the
//! unpacker:
//! - **every path a product takes:** whole tiles, a ragged `B`, a thin `A` (`m = 1`), `K` in blocks;
//! - **each face row's own exponent:** the 16 rows of a face lie at scales up to `2^7` apart, so that a datum decoded
//!   with another row's exponent (the transposed one's) is another number;
//! - **the transpose is real:** a square `B` read untransposed gives another product.

use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Operand};
use tt_tests::backend::{Sess, GATE_TILE, ON_SILICON};
use tt_tests::compare::assert_same_bits;
use tt_tests::data::unit_floats;

/// ttsim refuses a BFP2 operand of a product (`docs/learnings/ttsim-divergence.md`, row 121).
const FORMATS: &[BfpFormat] = if ON_SILICON {
    &[BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2]
} else {
    &[BfpFormat::Bfp8, BfpFormat::Bfp4]
};

fn with_session(f: impl FnOnce(&mut Sess<'_>)) {
    let tiles = if ON_SILICON {
        TileChoice::Count(4)
    } else {
        TileChoice::Exactly(GATE_TILE.0, GATE_TILE.1)
    };
    tt_tests::backend::with_session(tiles, f);
}

/// `[n, k]` values whose rows and columns of 16 lie at scales of their own.
fn scaled(seed: u64, n: usize, k: usize) -> Vec<f32> {
    let unit = unit_floats(seed, n * k);
    let at = |i: usize| {
        let (row, block) = (i / k, i % k / 16);
        ((row * 5 + block * 3) % 8) as i32
    };
    unit.iter()
        .enumerate()
        .map(|(i, v)| v * 2f32.powi(at(i)))
        .collect()
}

fn product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: Operand<'_>,
) -> Vec<f32> {
    let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let c = s.matmul_dram_as(a, b, how, 1 << 40, Elem::F32).unwrap();
    let v = s.download(&c).unwrap();
    s.free(c).unwrap();
    v
}

/// `A [m, k] @ B^T`, `B` `[n, k]` stored in `format`, against the same `B` widened.
fn check<T: tt_device::Transport>(
    s: &mut Session<T>,
    what: &str,
    [m, k, n]: [usize; 3],
    format: BfpFormat,
) {
    let a = s
        .upload(&unit_floats(m as u64 * 7 + k as u64, m * k), m, k)
        .unwrap();
    let values = scaled(n as u64 * 31 + k as u64, n, k);
    let b = s.upload_bfp(&values, n, k, format).unwrap();
    let wide = s.bfp_to_f32(&b.as_bfp().expect("a BFP tensor")).unwrap();
    let want = product(s, &a, Operand::transposed(&wide));
    let got = product(s, &a, Operand::transposed(&b));
    assert_same_bits(&got, &want, &format!("{what}, {format:?}"));
    for t in [a, b, wide] {
        s.free(t).unwrap();
    }
}

#[test]
fn a_transposed_bfp_b_is_its_widened_product_on_every_path() {
    with_session(|s| {
        for &format in FORMATS {
            check(s, "whole tiles", [64, 96, 64], format);
            check(s, "a ragged B", [40, 70, 33], format);
            check(s, "a thin A", [1, 160, 96], format);
            s.set_matmul_k_block_limit(std::num::NonZeroUsize::new(2));
            check(s, "K in blocks", [32, 192, 64], format);
            s.set_matmul_k_block_limit(None);
        }
    });
}

#[test]
fn a_transposed_bfp_b_is_not_read_untransposed() {
    with_session(|s| {
        let k = 64;
        let a = s.upload(&unit_floats(3, 32 * k), 32, k).unwrap();
        let b = s
            .upload_bfp(&scaled(5, k, k), k, k, BfpFormat::Bfp8)
            .unwrap();
        let (t, plain) = (
            product(s, &a, Operand::transposed(&b)),
            product(s, &a, Operand::new(&b, false)),
        );
        assert_ne!(t, plain, "a square B's transpose gives another product");
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
}
