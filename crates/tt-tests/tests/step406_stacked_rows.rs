//! A product of a few rows whose units read `A` from a stack of those rows (`tensor::stack_rows`,
//! `Session::set_stacked_a`), a tile for `32 / rows` of `K`, not two faces of each:
//!
//! - the stack holds each tile's rows where `matmul::BlockStreamLayout::a_offset` looks for them,
//!   by the host's own arithmetic;
//! - the product is bit for bit the one that reads `A`'s tiles, in every row it has, fresh and
//!   replayed. The negative control stacks each tile's rows from its second on, and must differ.
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{self, BlockStream, DramTensor, Elem, Pad};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 3;

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Values whose sums round, every row and tile its own.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 73 + seed) % 509) as f32 / 131.0 - 1.9 + ((i * 7 + seed) % 5) as f32 * 1e-2)
        .collect()
}

/// `values` as BF16, with special values among them.
fn bf16(n: usize, seed: usize) -> Vec<u16> {
    let mut v: Vec<u16> = values(n, seed)
        .iter()
        .map(|x| (x.to_bits() >> 16) as u16)
        .collect();
    // Signed zeros, a subnormal, an infinity, the largest and a NaN, in columns apart.
    let special = [0x0000, 0x8000, 0x0001, 0x7f80, 0x7f7f, 0x7fc0];
    for (i, s) in special.into_iter().enumerate() {
        v[(i * 977 + seed * 31) % n] = s;
    }
    v
}

fn activation<T: tt_device::Transport>(
    s: &mut Session<T>,
    bits: &[u16],
    rows: usize,
) -> DramTensor {
    let t = s.upload_bf16(bits, rows, bits.len() / rows).unwrap();
    DramTensor::from_bf16(t, Pad::Zero)
}

fn download<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<f32> {
    match t.as_bf16() {
        Some(t) => {
            let v = s.download_bf16(&t).unwrap();
            let wide = |h: u16| f32::from_bits(u32::from(h) << 16);
            v.into_iter().map(wide).collect()
        }
        None => s.download(t).unwrap(),
    }
}

#[test]
fn a_stack_holds_each_tile_s_rows_where_the_unpacker_reads_them() {
    with_session(|s| {
        for rows in 2..=8usize {
            let kt = 21;
            let bits = bf16(rows * 32 * kt, rows);
            let t = activation(s, &bits, rows);
            let stack = s.stack_rows(&t).unwrap();
            let got = download(s, &stack);
            let height = rows.next_power_of_two();
            let cols = stack.cols;
            assert_eq!([stack.rows, cols], [32, 32 * (kt * height).div_ceil(32)]);
            for (i, &want) in bits.iter().enumerate() {
                let (r, c) = (i / (32 * kt), i % (32 * kt));
                let line = c / 32 * height + r;
                let at = (line % 32) * cols + line / 32 * 32 + c % 32;
                let (got, want) = (got[at].to_bits(), u32::from(want) << 16);
                let nan = f32::from_bits(want).is_nan() && f32::from_bits(got).is_nan();
                assert!(
                    got == want || nan,
                    "{rows} rows, [{r}, {c}]: {got:#x}, {want:#x}"
                );
            }
            s.free(stack).unwrap();
            s.free(t).unwrap();
        }
    });
}

#[test]
fn a_product_of_stacked_rows_is_the_product_bit_for_bit() {
    with_session(|s| {
        let route = SrcRoute::Edges {
            a: TileFormat::BF16,
            b: TileFormat::BFP8,
        };
        let (kt, nt) = (32, 13);
        let (k, n) = (32 * kt, 32 * nt);
        let b = s
            .upload_bfp(&values(k * n, 5), k, n, BfpFormat::Bfp8)
            .unwrap();
        // A BF16 result out of a 32-bit `Dst` is the card's alone (`ttsim-divergence.md`).
        let narrow = match cfg!(feature = "silicon") {
            true => Elem::BF16,
            false => Elem::F32,
        };
        for (rows, block, out) in [
            (4, [1, 16, 5], narrow),
            (4, [1, 8, 2], Elem::F32),
            (2, [1, 16, 4], narrow),
            (3, [1, 16, 1], narrow),
            (8, [1, 4, 5], Elem::F32),
            (5, [1, 12, 3], narrow),
        ] {
            let a = activation(s, &bf16(rows * k, rows), rows);
            s.set_block_stream(BlockStream::Fixed(block));
            let mut run = |stacked: bool, shifted: bool| {
                s.set_stacked_a(stacked);
                tensor::probe_stack_shift(shifted);
                let read = tensor::stacks_read();
                let y = s
                    .matmul_dram_as(
                        &a,
                        false,
                        &b,
                        false,
                        route,
                        Fidelity::HiFi2,
                        BUDGET * 40,
                        out,
                    )
                    .unwrap();
                let v = download(s, &y);
                s.free(y).unwrap();
                assert_eq!(tensor::stacks_read() - read, u64::from(stacked));
                // The same product captured, then replayed.
                let zeros = vec![0u32; rows * k];
                s.begin_trace().unwrap();
                let y = s
                    .matmul_dram_as(
                        &a,
                        false,
                        &b,
                        false,
                        route,
                        Fidelity::HiFi2,
                        BUDGET * 40,
                        out,
                    )
                    .unwrap();
                let id = s.end_trace().unwrap();
                let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let v = bits(v);
                assert!(v != zeros, "a product of nothing");
                for _ in 0..2 {
                    s.replay(id).unwrap();
                    assert!(bits(download(s, &y)) == v, "stacked {stacked}: replayed");
                }
                tensor::probe_stack_shift(false);
                s.release_trace(id).unwrap();
                s.free(y).unwrap();
                v
            };
            let want = run(false, false);
            let what = format!("{rows} rows in {block:?}");
            assert!(run(true, false) == want, "{what}: bits");
            assert!(run(true, true) != want, "{what}: the control");
            s.free(a).unwrap();
        }
        s.set_block_stream(BlockStream::Auto);
        s.free(b).unwrap();
    });
}

/// A few-row BF16 result's own op writes its stack beside it, and a product reads that: no op to
/// stack it, and the same bits as with stacking off. By an element-wise op and by a stream's norm
/// (`Session::sum_norm_add`). On the card alone: a BF16 result out of a 32-bit `Dst`.
#[cfg(feature = "silicon")]
#[test]
fn a_result_s_own_stack_is_what_its_product_reads() {
    use tt_kernels::tensor::Eltwise;
    with_session(|s| {
        let route = SrcRoute::Edges {
            a: TileFormat::BF16,
            b: TileFormat::BFP8,
        };
        let (rows, k, n) = (4, 32 * 40, 32 * 7);
        let b = s
            .upload_bfp(&values(k * n, 5), k, n, BfpFormat::Bfp8)
            .unwrap();
        let [x, y] = [3, 4].map(|seed| s.upload(&values(rows * k, seed), rows, k).unwrap());
        let scale: Vec<f32> = (0..32).flat_map(|_| values(k, 9)).collect();
        let scale = s.upload(&scale, 32, k).unwrap();
        s.set_block_stream(BlockStream::Fixed([1, 10, 3]));
        let mut run = |norm: bool, stacked: bool, shifted: bool| {
            s.set_stacked_a(stacked);
            tensor::probe_stack_shift(shifted);
            let (read, made) = (tensor::stacks_read(), tensor::stacks_made());
            let a = match norm {
                true => {
                    let then = Some((&scale, 1e-6, Elem::BF16));
                    let (sum, normed) = s.sum_norm_add([&x, &y], (&scale, 1e-6), &x, then).unwrap();
                    s.free(sum).unwrap();
                    normed.unwrap()
                }
                false => {
                    let mul = Eltwise {
                        kind: tt_kernels::kind::MUL,
                        scalar: 0.0,
                        scalar2: 0.0,
                    };
                    s.eltwise3_as(mul, &x, Some(&y), None, Some(Elem::BF16))
                        .unwrap()
                }
            };
            let out = s
                .matmul_dram_as(
                    &a,
                    false,
                    &b,
                    false,
                    route,
                    Fidelity::HiFi2,
                    BUDGET * 40,
                    Elem::BF16,
                )
                .unwrap();
            tensor::probe_stack_shift(false);
            assert_eq!(tensor::stacks_read() - read, u64::from(stacked));
            assert_eq!(tensor::stacks_made() - made, 0, "an op to stack it");
            let v = download(s, &out);
            for t in [a, out] {
                s.free(t).unwrap();
            }
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        };
        for norm in [false, true] {
            let want = run(norm, false, false);
            assert!(run(norm, true, false) == want, "norm {norm}: bits");
            assert!(run(norm, true, true) != want, "norm {norm}: the control");
        }
        s.set_block_stream(BlockStream::Auto);
        for t in [x, y, scale, b] {
            s.free(t).unwrap();
        }
    });
}
