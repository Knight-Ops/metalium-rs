//! A matmul's transposed `A` transposed by the product's kernel (`docs/guide/matmul.md`,
//! `matmul::set_turn_a`): the mover reads each of `A`'s tiles as it lies, into the slot its transpose
//! belongs in, and the kernel turns them there before the product. The mover's own transpose moves a
//! tile one datum at a time, ~10 us on silicon.
//!
//! The claims, every one bit for bit, on data with every special value (signed zeros, subnormals,
//! infinities, NaN payloads, the largest finite):
//! - **the same product as the mover's transpose**, and as the plain product of an `A` the host
//!   transposed;
//! - **every path a product takes:** whole tiles, ragged operands, a thin `A` (`m = 1`), `K` in blocks
//!   through GDDR, 2-D blocks with `K` streamed through L1, `A` held in its slots across a unit's
//!   blocks, `B` transposed too, and a batched product of blocks inside larger tensors.
//!
//! Each case is watched failing with the faces of a tile left where they are
//! (`probe_turn_keeps_faces`), which also shows that the kernel, not the mover, turned it.

use std::num::NonZeroUsize;
use tt_kernels::matmul::{probe_turn_keeps_faces, set_turn_a, Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{Block, BlockStream, DramTensor, Operand};
use tt_tests::backend::{Sess, GATE_TILE, ON_SILICON};
use tt_tests::compare::bits;
use tt_tests::harness::BUDGET;

fn with_session(f: impl FnOnce(&mut Sess<'_>)) {
    let tiles = if ON_SILICON {
        TileChoice::Count(4)
    } else {
        TileChoice::Exactly(GATE_TILE.0, GATE_TILE.1)
    };
    tt_tests::backend::with_session(tiles, f);
}

/// Ordinary values of several magnitudes, with every special value among them where `special`.
fn values(seed: u64, n: usize, special: bool) -> Vec<f32> {
    const SPECIAL: [u32; 10] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0x7f7f_ffff,
        0x0080_0000,
        0x6080_0000,
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Few enough that most outputs stay finite, and so show which terms they summed.
            if special && i % 997 == 11 {
                return f32::from_bits(SPECIAL[(s >> 33) as usize % SPECIAL.len()]);
            }
            let scale = [1.0e-3f32, 1.0, 37.0][i % 3];
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn transpose(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| v[(i % rows) * cols + i / rows])
        .collect()
}

/// How a transposed `A` is read.
#[derive(Clone, Copy, PartialEq)]
enum By {
    Kernel,
    Mover,
    /// The kernel, each tile's faces left where they are.
    WrongKernel,
}

/// `f` with a transposed `A` read `by`.
fn read_by<R>(by: By, f: impl FnOnce() -> R) -> R {
    set_turn_a(by != By::Mover);
    probe_turn_keeps_faces(by == By::WrongKernel);
    let made = f();
    probe_turn_keeps_faces(false);
    set_turn_a(true);
    made
}

fn mm<T: tt_device::Transport>(
    s: &mut Session<T>,
    (a, at): (&DramTensor, bool),
    (b, bt): (&DramTensor, bool),
) -> Vec<u32> {
    let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let c = s
        .matmul_dram(Operand::new(a, at), Operand::new(b, bt), how, BUDGET)
        .unwrap();
    let v = s.download(&c).unwrap();
    s.free(c).unwrap();
    bits(&v)
}

/// A product, and how it is cut.
struct Case {
    mkn: [usize; 3],
    k_block: Option<usize>,
    block: BlockStream,
    what: &'static str,
}

#[test]
fn a_kernel_transposed_a_is_the_movers_product_bit_for_bit() {
    let case = |mkn, k_block, block, what| Case {
        mkn,
        k_block,
        block,
        what,
    };
    let (off, fixed) = (BlockStream::Off, |b| BlockStream::Fixed(b));
    let cases = [
        case([64, 64, 96], None, off, "whole tiles"),
        case([37, 70, 45], None, off, "ragged"),
        case([1, 128, 64], None, off, "thin A (m = 1)"),
        case([32, 256, 32], Some(2), off, "K in blocks of 2 tiles"),
        case([33, 96, 70], Some(1), off, "ragged, K in blocks of 1 tile"),
        case([64, 64, 320], None, off, "A held across blocks"),
        case([96, 192, 160], None, fixed([2, 2, 3]), "K streamed"),
        case([70, 165, 40], None, fixed([3, 2, 2]), "ragged, K streamed"),
        case(
            [256, 256, 64],
            None,
            BlockStream::Auto,
            "as the planner cuts it",
        ),
    ];
    with_session(|s| {
        for Case {
            mkn: [m, k, n],
            k_block,
            block,
            what,
        } in cases
        {
            for b_transposed in [false, true] {
                let label = format!("[{k}, {m}]^T @ [{k}, {n}], {what}, B^T {b_transposed}");
                // One row's special value would be in every output, which then show nothing else.
                let av = values((m * 1000 + k) as u64, k * m, m > 1);
                let bv = values((n * 1000 + k + 7) as u64, k * n, false);
                let a = s.upload(&av, k, m).unwrap();
                let a_plain = s.upload(&transpose(&av, k, m), m, k).unwrap();
                let b = match b_transposed {
                    true => s.upload(&transpose(&bv, k, n), n, k).unwrap(),
                    false => s.upload(&bv, k, n).unwrap(),
                };
                s.set_matmul_k_block_limit(k_block.and_then(NonZeroUsize::new));
                s.set_block_stream(block);
                let b_side = (&b, b_transposed);
                let [kernel, mover, wrong] = [By::Kernel, By::Mover, By::WrongKernel]
                    .map(|by| read_by(by, || mm(s, (&a, true), b_side)));
                let plain = mm(s, (&a_plain, false), b_side);
                assert!(kernel == mover, "{label}: against the mover's transpose");
                assert!(kernel == plain, "{label}: against A^T plain");
                assert!(wrong != mover, "{label}: the faces were not the kernel's");
                for t in [a, a_plain, b] {
                    s.free(t).unwrap();
                }
            }
        }
        s.set_matmul_k_block_limit(None);
    });
}

/// Attention's backward products, `P^T @ g` and `S^T @ Q`: a head's blocks inside larger tensors, past
/// their first rows and columns, each head's tiles another's neighbours.
#[test]
fn a_batched_product_with_a_transposed_is_the_movers_bit_for_bit() {
    with_session(|s| {
        let (heads, k, m, n) = (4usize, 96usize, 64usize, 32usize);
        let p = s
            .upload(&values(1, heads * k * 2 * m, true), heads * k, 2 * m)
            .unwrap();
        let g = s
            .upload(&values(2, k * heads * n, false), k, heads * n)
            .unwrap();
        let block = |at, transposed| Block { at, transposed };
        let items: Vec<(Block, Block)> = (0..heads)
            .map(|h| (block([h * k, (h % 2) * m], true), block([0, h * n], false)))
            .collect();
        for stream in [BlockStream::Off, BlockStream::Fixed([2, 2, 1])] {
            s.set_block_stream(stream);
            let [kernel, mover, wrong] = [By::Kernel, By::Mover, By::WrongKernel].map(|by| {
                read_by(by, || {
                    let how = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into();
                    let c = s
                        .matmul_dram_batched(&p, &g, &items, [m, k, n], how, BUDGET)
                        .unwrap();
                    let v = s.download(&c).unwrap();
                    s.free(c).unwrap();
                    bits(&v)
                })
            });
            assert!(kernel == mover, "{stream:?}: against the mover's transpose");
            assert!(
                wrong != mover,
                "{stream:?}: the faces were not the kernel's"
            );
            assert!(kernel.iter().any(|&v| f32::from_bits(v).is_normal()));
        }
        for t in [p, g] {
            s.free(t).unwrap();
        }
    });
}
