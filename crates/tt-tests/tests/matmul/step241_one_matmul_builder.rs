//! One matmul builder for every pair of edge formats (`docs/guide/matmul.md`,
//! ADR 0004): `Session::matmul_dram` takes each operand in its own format -- FP32, BF16 or BFP8/4/2,
//! `A` or `B` -- and multiplies the values it decodes to through the block-stream path
//! (`SrcRoute::Edges`), where BF16 x BF16 and same-format BFP products had builders of their own.
//!
//! - **Every pair** equals the FP32 product of the operands' decoded values, bit for bit (the
//!   specification: a packed datum is moved into `Src` as it is, a BF16 or BFP value is a TF32 one
//!   with its low bits clear), on every path a product takes: whole `K`, ragged, `K` blocks, 2-D
//!   blocks with `K` streamed, looped and not.
//! - **H3 for every pair, and where it ends.** With `Session::set_derived_fidelity`, a product asked
//!   at HiFi4 runs only the phases its edge formats need (`SrcRoute::full_precision`): HiFi4's bits
//!   for every pair while no product overflows FP32 -- and not past that (a product of `1e30`s):
//!   the derived phases are another contract, so they stay opt-in.
//! - **The pairs the old builders took** (BF16 x BF16, `bf16::matmul`; BFP x BFP of one format,
//!   `bfp::matmul`) equalled those builders bit for bit, signed zeros and subnormals included
//!   (`3bc1d89`, ttsim and card 0 `1793162345`), before they were deleted; with specials they equal
//!   the decoded product still.
//! - A BF16 operand whose padding is not known to be zero is repaired before it is read
//!   (`Session::meet`), and gives the same bits.
//!
//! - **A packed `A`'s tile whole in `SrcB`** (roadmap W1): with `A` BF16 (laid as a weight or
//!   interleaved as an activation) or BFP, the orders that hold it whole (`PairOrder::SrcBWhole`,
//!   `PairOrder::Tiles`) give the decoded product at HiFi4 and at the pair's full-precision phases,
//!   and the faces order's bits at HiFi2 and LoFi, beside every `B`, on every path.
//!
//! Controls: a packed operand's raw FP32 values give another product; a transposed packed `A` is
//! refused; `A` whole in `SrcB` with only its first face row unpacked
//! (`matmul::probe_half_whole_srcb`) gives another product, and the faces order is untouched by it.
//!
//! BFP2 runs on silicon only (ttsim refuses its `Src` format); BF16 tiles are made on the host on
//! ttsim (it refuses the packer's BF16 narrowing).
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{set_pair_order, Fidelity, PairOrder, SrcRoute};
use tt_kernels::session::{Session, Spread};
use tt_kernels::tensor::Operand;
use tt_kernels::tensor::{BlockStream, DramTensor, Pad};
use tt_tests::backend::{with_tiles, Sess};
use tt_tests::compare::assert_same_bits;
use tt_tests::data::unit_floats;

/// `v` rounded to BF16 (ties to even), held in F32.
fn bf16(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
}

fn with_session(f: impl FnOnce(&mut Sess<'_>)) {
    with_tiles(8, |s| {
        s.set_batching(true).unwrap();
        f(s);
    });
}

/// The edge formats a gate runs: ttsim refuses BFP2's `Src` format (`step94`).
fn formats() -> Vec<TileFormat> {
    let mut v = vec![
        TileFormat::FP32,
        TileFormat::BF16,
        TileFormat::BFP8,
        TileFormat::BFP4,
    ];
    if cfg!(feature = "silicon") {
        v.push(TileFormat::BFP2);
    }
    v
}

/// `vals` as a `[rows, cols]` operand stored in `format`, and the FP32 tensor of the values it
/// decodes to.
fn operand<T: tt_device::Transport>(
    s: &mut Session<T>,
    format: TileFormat,
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (DramTensor, DramTensor) {
    if format == TileFormat::FP32 {
        return (
            s.upload(vals, rows, cols).unwrap(),
            s.upload(vals, rows, cols).unwrap(),
        );
    }
    if format == TileFormat::BF16 {
        let rounded: Vec<f32> = vals.iter().map(|&v| bf16(v)).collect();
        let bits: Vec<u16> = rounded.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        return (
            s.upload_bf16_weight(&bits, rows, cols).unwrap(),
            s.upload(&rounded, rows, cols).unwrap(),
        );
    }
    let bfp = BfpFormat::of(format).expect("a BFP format");
    let w = s.upload(vals, rows, cols).unwrap();
    let packed = s.bfp_from_f32(&w, bfp).unwrap();
    let decoded = s.bfp_to_f32(&packed).unwrap();
    s.free(w).unwrap();
    (DramTensor::from_bfp(packed), decoded)
}

fn mm<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    fidelity: Fidelity,
) -> DramTensor {
    s.matmul_dram(a, b, (SrcRoute::Tf32FromFp32, fidelity), 1 << 40)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// One product: `(m, k, n)`, the K-block limit, the block-stream mode, and what it takes.
type Case = (
    usize,
    usize,
    usize,
    Option<usize>,
    BlockStream,
    &'static str,
);

const CASES: [Case; 6] = [
    (64, 256, 96, None, BlockStream::Off, "whole K, slots"),
    (
        37,
        100,
        70,
        None,
        BlockStream::Off,
        "ragged in every dimension",
    ),
    (64, 256, 96, Some(2), BlockStream::Off, "K blocks"),
    (1, 1024, 128, None, BlockStream::Off, "one row"),
    (
        96,
        256,
        128,
        None,
        BlockStream::Fixed([2, 2, 2]),
        "2-D blocks, K streamed",
    ),
    (
        70,
        288,
        100,
        None,
        BlockStream::Fixed([2, 3, 2]),
        "2-D blocks, ragged",
    ),
];

/// Every pair of edge formats: the product of the values the operands decode to.
#[test]
fn every_pair_of_edge_formats_multiplies_its_decoded_values() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        for fa in formats() {
            for fb in formats() {
                for (seed, (m, k, n, limit, block, what)) in CASES.into_iter().enumerate() {
                    let what = format!("{:?} x {:?}, {what}", fa.l1(), fb.l1());
                    let seed = seed as u64;
                    let (a, da) = operand(s, fa, &unit_floats(100 + seed, m * k), m, k);
                    let (b, db) = operand(s, fb, &unit_floats(200 + seed, k * n), k, n);
                    s.set_matmul_k_block_limit(limit.and_then(std::num::NonZeroUsize::new));
                    s.set_block_stream(block);
                    let loops: &[bool] = match block {
                        BlockStream::Off => &[true],
                        _ => &[true, false],
                    };
                    for &looped in loops {
                        tt_kernels::matmul::set_block_loops(looped);
                        let want = mm(s, &da, &db, Fidelity::HiFi4);
                        let got = mm(s, &a, &b, Fidelity::HiFi4);
                        let want_v = s.download(&want).unwrap();
                        assert!(want_v.iter().any(|&v| v != 0.0), "{what}: an empty product");
                        assert_same_bits(
                            &s.download(&got).unwrap(),
                            &want_v,
                            &format!("{what}, looped {looped}"),
                        );
                        for t in [want, got] {
                            s.free(t).unwrap();
                        }
                    }
                    tt_kernels::matmul::set_block_loops(true);
                    for t in [a, da, b, db] {
                        s.free(t).unwrap();
                    }
                }
                s.set_matmul_k_block_limit(None);
                s.set_block_stream(BlockStream::Auto);
            }
        }
    });
}

/// Values with signed zeros, subnormals and wide binades among ordinary ones, every eighth.
fn specials(seed: u64, n: usize) -> Vec<f32> {
    let extra = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x0040_0000),
        1.0e-30,
        -3.0e30,
        65504.0,
        -1.0e-3,
    ];
    unit_floats(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, v)| if i % 8 == 3 { extra[(i / 8) % 8] } else { v })
        .collect()
}

/// The pairs the old builders took -- BF16 x BF16 and BFP x BFP of one format -- with signed zeros,
/// subnormals and wide binades: the decoded product (the old builders' bits, `3bc1d89`).
#[test]
fn the_old_builders_pairs_are_their_bits() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        let pairs: Vec<TileFormat> = formats()
            .into_iter()
            .filter(|&f| f != TileFormat::FP32)
            .collect();
        for f in pairs {
            for (seed, (m, k, n, limit, _, what)) in CASES.into_iter().enumerate() {
                let what = format!("{:?}, {what}", f.l1());
                let seed = seed as u64;
                let make = |v: Vec<f32>| -> Vec<f32> {
                    // BFP takes finite values only; its compression handles the rest.
                    if f == TileFormat::BF16 {
                        v
                    } else {
                        v.into_iter().map(|x| x.clamp(-1.0e30, 1.0e30)).collect()
                    }
                };
                let (a, da) = operand(s, f, &make(specials(300 + seed, m * k)), m, k);
                let (b, db) = operand(s, f, &make(specials(400 + seed, k * n)), k, n);
                s.set_matmul_k_block_limit(limit.and_then(std::num::NonZeroUsize::new));
                let got = mm(s, &a, &b, Fidelity::HiFi4);
                let old = mm(s, &da, &db, Fidelity::HiFi4);
                let got_v = s.download(&got).unwrap();
                assert_same_bits(&got_v, &s.download(&old).unwrap(), &what);
                // A BF16 operand whose padding is not known zero is repaired first.
                if f == TileFormat::BF16 {
                    a.set_pad(Pad::Undefined);
                    b.set_pad(Pad::Undefined);
                    let repaired = mm(s, &a, &b, Fidelity::HiFi4);
                    assert_same_bits(
                        &s.download(&repaired).unwrap(),
                        &got_v,
                        &format!("{what}, padding repaired"),
                    );
                    s.free(repaired).unwrap();
                }
                for t in [a, da, b, db, got, old] {
                    s.free(t).unwrap();
                }
            }
            s.set_matmul_k_block_limit(None);
        }
    });
}

/// The controls: a packed operand's raw FP32 values are not what it holds, and a packed `A` is
/// read as it lies.
#[test]
fn packed_operands_are_their_own_values_and_read_as_they_lie() {
    with_session(|s| {
        let (m, k, n) = (32, 256, 64);
        let (va, vb) = (unit_floats(1, m * k), unit_floats(2, k * n));
        for f in formats().into_iter().filter(|&f| f != TileFormat::FP32) {
            let (a, da) = operand(s, f, &va, m, k);
            let raw = s.upload(&va, m, k).unwrap();
            let b = s.upload(&vb, k, n).unwrap();
            let (got, want) = (
                mm(s, &a, &b, Fidelity::HiFi4),
                mm(s, &raw, &b, Fidelity::HiFi4),
            );
            assert_ne!(
                s.download(&got).unwrap(),
                s.download(&want).unwrap(),
                "{f:?} storage must round `A`'s low bits away"
            );
            let at = s.upload(&va, k, m).unwrap();
            let (packed_t, dt) = operand(s, f, &va, k, m);
            assert!(
                s.matmul_dram(
                    Operand::transposed(&packed_t),
                    &b,
                    (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
                    1 << 40
                )
                .is_err(),
                "{f:?}: a transposed packed `A`"
            );
            for t in [a, da, raw, b, got, want, at, packed_t, dt] {
                s.free(t).unwrap();
            }
        }
    });
}

/// Hypothesis H3 for every pair of edge formats, and its boundary: the derived phases give HiFi4's
/// bits wherever the products stay in FP32's range, signed zeros and subnormals included, and other
/// bits once products overflow it.
#[test]
fn derived_phases_are_hifi4_until_a_product_overflows() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        let (m, k, n) = (64, 256, 96);
        for (huge, what) in [(1.0e15f32, "in range"), (1.0e30, "overflowing")] {
            let vals = |seed, len| -> Vec<f32> {
                specials(seed, len)
                    .into_iter()
                    .map(|x| if x.abs() > 1.0 { x.signum() * huge } else { x })
                    .collect()
            };
            let mut differ = 0;
            for fa in formats() {
                for fb in formats() {
                    let (a, da) = operand(s, fa, &vals(500, m * k), m, k);
                    let (b, db) = operand(s, fb, &vals(600, k * n), k, n);
                    s.set_derived_fidelity(false);
                    let hifi4 = mm(s, &a, &b, Fidelity::HiFi4);
                    s.set_derived_fidelity(true);
                    let derived = mm(s, &a, &b, Fidelity::HiFi4);
                    s.set_derived_fidelity(false);
                    let (h, d) = (s.download(&hifi4).unwrap(), s.download(&derived).unwrap());
                    let fewer =
                        SrcRoute::edges(fa, fb).unwrap().full_precision() != Fidelity::HiFi4;
                    if !fewer || huge < 1.0e20 {
                        assert_same_bits(&d, &h, &format!("{fa:?} x {fb:?}, {what}"));
                    } else if h.iter().zip(&d).any(|(x, y)| x.to_bits() != y.to_bits()) {
                        differ += 1;
                    }
                    for t in [a, da, b, db, hifi4, derived] {
                        s.free(t).unwrap();
                    }
                }
            }
            if huge > 1.0e20 {
                assert!(
                    differ > 0,
                    "overflowing products: the derived phases' bits differ"
                );
            }
        }
    });
}

/// The control for `matmul::probe_skip_reload` (roadmap W1's bound on packer L1 accumulation,
/// `silicon_probe_performance_contract`): with it on, every path that continues a K chunk from its
/// priors (K blocks; 2-D blocks with `K` streamed, looped and not) still completes -- the
/// handshake with the math role is kept -- and gives another product, so the hook reaches each
/// path's reload. Set in the forked child, before its session builds any program (the hook is
/// read when programs are built), so no other test's process sees it.
#[test]
fn a_skipped_reload_completes_and_is_another_product() {
    with_session(|s| {
        tt_kernels::matmul::probe_skip_reload(true);
        s.set_spread(Spread::Fixed(4));
        for (m, k, n, limit, block, what) in [CASES[2], CASES[4]] {
            let ints = |len: usize, seed: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| ((i * 7 + seed) % 5) as f32 - 2.0)
                    .collect()
            };
            let (av, bv) = (ints(m * k, 1), ints(k * n, 3));
            let a = s.upload(&av, m, k).unwrap();
            let b = s.upload(&bv, k, n).unwrap();
            s.set_matmul_k_block_limit(limit.and_then(std::num::NonZeroUsize::new));
            s.set_block_stream(block);
            let loops: &[bool] = match block {
                BlockStream::Off => &[true],
                _ => &[true, false],
            };
            for &looped in loops {
                tt_kernels::matmul::set_block_loops(looped);
                let c = mm(s, &a, &b, Fidelity::HiFi4);
                let got = s.download(&c).unwrap();
                s.free(c).unwrap();
                let wrong = (0..m * n).any(|e| {
                    let (i, j) = (e / n, e % n);
                    let exact: f32 = (0..k).map(|q| av[i * k + q] * bv[q * n + j]).sum();
                    got[e] != exact
                });
                assert!(wrong, "{what}, looped {looped}: the reload was not skipped");
            }
            tt_kernels::matmul::set_block_loops(true);
            s.set_matmul_k_block_limit(None);
            s.set_block_stream(BlockStream::Auto);
            for t in [a, b] {
                s.free(t).unwrap();
            }
        }
    });
}

/// `matmul::probe_accumulate`: chunks added up in L1 by the packer give the product (whole numbers, so
/// that no sum rounds), and with every chunk added to the half the last one does not write, they
/// do not. The next product, without it, is right too: no state of the packer stays.
#[test]
fn chunks_accumulated_by_the_packer_give_the_product() {
    let (m, k, n) = (96, 256, 128);
    let ints = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7 + seed) % 5) as f32 - 2.0)
            .collect()
    };
    // Four chunks: the last is in half 1. Operands of its own each time: the control reads a half it
    // never wrote, and a card's L1 still holds the product before.
    let halves = [(Some(1), true), (None, true), (Some(0), false)];
    let arms = [false, true].map(|replayed| halves.map(|(half, right)| (replayed, half, right)));
    for (seed, (replayed, half, right)) in arms.into_iter().flatten().enumerate() {
        let (av, bv) = (ints(m * k, 1 + seed), ints(k * n, 3));
        with_session(|s| {
            tt_kernels::matmul::probe_pack_replayed(replayed);
            tt_kernels::matmul::probe_accumulate(half);
            tt_kernels::matmul::set_dst_subblocks(true);
            s.set_spread(Spread::Fixed(4));
            let a = s.upload(&av, m, k).unwrap();
            let b = s.upload(&bv, k, n).unwrap();
            s.set_block_stream(BlockStream::Fixed([2, 2, 2]));
            for again in [false, true] {
                if again {
                    tt_kernels::matmul::probe_accumulate(None);
                }
                let c = mm(s, &a, &b, Fidelity::HiFi4);
                let got = s.download(&c).unwrap();
                let same = (0..m * n).all(|e| {
                    let (i, j) = (e / n, e % n);
                    let exact: f32 = (0..k).map(|q| av[i * k + q] * bv[q * n + j]).sum();
                    got[e] == exact
                });
                assert_eq!(same, right || again, "into half {half:?}, again {again}");
            }
        });
    }
}

/// `vals` rounded to BF16 and uploaded interleaved, as an activation lies
/// (`Session::upload_bf16`), and the FP32 tensor of its values.
fn bf16_activation<T: tt_device::Transport>(
    s: &mut Session<T>,
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (DramTensor, DramTensor) {
    let rounded: Vec<f32> = vals.iter().map(|&v| bf16(v)).collect();
    let bits: Vec<u16> = rounded.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    (
        DramTensor::from_bf16(s.upload_bf16(&bits, rows, cols).unwrap(), Pad::Zero),
        s.upload(&rounded, rows, cols).unwrap(),
    )
}

/// Specials (signed zeros, subnormals, wide binades) kept in range: no product overflows FP32,
/// so the full-precision phases are HiFi4's bits (H3's boundary, above).
fn in_range(seed: u64, n: usize) -> Vec<f32> {
    specials(seed, n)
        .into_iter()
        .map(|x| {
            if x.abs() > 1.0 {
                x.signum() * 1.0e15
            } else {
                x
            }
        })
        .collect()
}

/// Roadmap W1, "a packed tile whole in `SrcB`": a packed `A` (BF16 laid as a weight or as an
/// activation, BFP8/4, BFP2 on silicon) held whole in `SrcB` (`PairOrder::SrcBWhole`, and with `B`
/// whole too, `PairOrder::Tiles`) beside every `B`:
/// - the product of the decoded values (FP32, `PairOrder::Auto`) at HiFi4 and at the pair's
///   full-precision phases;
/// - the faces order's bits at HiFi2 and LoFi, where the product is no longer the FP32 one;
///
/// on every path a product takes, and on sixteen rows (one face row live in a tile's second
/// half) and one (the 512-datum unpack).
#[test]
fn whole_tile_orders_give_every_packed_a_its_bits() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(4));
        let mut cases = CASES.to_vec();
        cases.push((16, 256, 96, None, BlockStream::Off, "sixteen rows"));
        let mut kinds: Vec<(TileFormat, bool)> = vec![(TileFormat::BF16, true)];
        kinds.extend(
            formats()
                .into_iter()
                .filter(|&f| f != TileFormat::FP32)
                .map(|f| (f, false)),
        );
        let orders = [PairOrder::SrcBWhole, PairOrder::Tiles];
        for (fa, activation) in kinds {
            for fb in formats() {
                let full = SrcRoute::edges(fa, fb).unwrap().full_precision();
                for (seed, &(m, k, n, limit, block, what)) in cases.iter().enumerate() {
                    let what = format!(
                        "{:?}{} x {:?}, {what}",
                        fa.l1(),
                        if activation { " activation" } else { "" },
                        fb.l1()
                    );
                    let seed = seed as u64;
                    let av = in_range(700 + seed, m * k);
                    let (a, da) = if activation {
                        bf16_activation(s, &av, m, k)
                    } else {
                        operand(s, fa, &av, m, k)
                    };
                    let (b, db) = operand(s, fb, &in_range(800 + seed, k * n), k, n);
                    s.set_matmul_k_block_limit(limit.and_then(std::num::NonZeroUsize::new));
                    s.set_block_stream(block);
                    let loops: &[bool] = match block {
                        BlockStream::Off => &[true],
                        _ => &[true, false],
                    };
                    for &looped in loops {
                        tt_kernels::matmul::set_block_loops(looped);
                        set_pair_order(PairOrder::Auto);
                        let want = mm(s, &da, &db, Fidelity::HiFi4);
                        let want_v = s.download(&want).unwrap();
                        s.free(want).unwrap();
                        assert!(want_v.iter().any(|&v| v != 0.0), "{what}: an empty product");
                        let mut fidelities = vec![Fidelity::HiFi4];
                        if full != Fidelity::HiFi4 {
                            fidelities.push(full);
                        }
                        for order in orders {
                            set_pair_order(order);
                            for &fidelity in &fidelities {
                                let got = mm(s, &a, &b, fidelity);
                                assert_same_bits(
                                    &s.download(&got).unwrap(),
                                    &want_v,
                                    &format!("{what}, looped {looped}, {order:?}, {fidelity:?}"),
                                );
                                s.free(got).unwrap();
                            }
                        }
                        for fidelity in [Fidelity::HiFi2, Fidelity::Lo] {
                            set_pair_order(PairOrder::Faces);
                            let faces = mm(s, &a, &b, fidelity);
                            let faces_v = s.download(&faces).unwrap();
                            s.free(faces).unwrap();
                            for order in orders {
                                set_pair_order(order);
                                let got = mm(s, &a, &b, fidelity);
                                assert_same_bits(&s.download(&got).unwrap(), &faces_v, &format!(
                                        "{what}, looped {looped}, {order:?}, {fidelity:?} against faces"
                                    ));
                                s.free(got).unwrap();
                            }
                        }
                    }
                    set_pair_order(PairOrder::Auto);
                    tt_kernels::matmul::set_block_loops(true);
                    for t in [a, da, b, db] {
                        s.free(t).unwrap();
                    }
                }
                s.set_matmul_k_block_limit(None);
                s.set_block_stream(BlockStream::Auto);
            }
        }
    });
}

/// The control for the gate above: with `matmul::probe_half_whole_srcb` an order that holds `A`
/// whole in `SrcB` unpacks only its first face row, so a tile's rows 16-31 take stale `SrcB` rows
/// and the product differs from the exact one (small integers) in many outputs; the faces order, which never
/// unpacks `A` whole, is untouched. So the gate's forced orders do take the whole `SrcB` unpack.
/// Set in the forked child before its session builds any program (the hook is read when programs
/// are built).
#[test]
fn a_half_whole_srcb_unpack_is_another_product() {
    with_session(|s| {
        tt_kernels::matmul::probe_half_whole_srcb(true);
        s.set_spread(Spread::Fixed(4));
        let (m, k, n) = (64, 256, 96);
        let ints = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * 7 + seed) % 5) as f32 - 2.0)
                .collect()
        };
        let (av, bv) = (ints(m * k, 1), ints(k * n, 3));
        // The host's exact sums (the hook would cut an FP32 `A` held whole as well).
        let want_v: Vec<f32> = (0..m * n)
            .map(|e| {
                let (i, j) = (e / n, e % n);
                (0..k).map(|q| av[i * k + q] * bv[q * n + j]).sum()
            })
            .collect();
        for fa in [TileFormat::BF16, TileFormat::BFP8] {
            let (a, da) = operand(s, fa, &av, m, k);
            let (b, db) = operand(s, TileFormat::BF16, &bv, k, n);
            for order in [PairOrder::Faces, PairOrder::SrcBWhole, PairOrder::Tiles] {
                set_pair_order(order);
                let got = mm(s, &a, &b, Fidelity::HiFi4);
                let got_v = s.download(&got).unwrap();
                s.free(got).unwrap();
                let differ = got_v
                    .iter()
                    .zip(&want_v)
                    .filter(|(g, w)| g.to_bits() != w.to_bits())
                    .count();
                if order == PairOrder::Faces {
                    assert_eq!(
                        differ, 0,
                        "{fa:?}: the faces order does not unpack `A` whole"
                    );
                } else {
                    assert!(
                        differ >= m * n / 4,
                        "{fa:?}, {order:?}: only {differ} of {} outputs differ",
                        m * n
                    );
                }
            }
            set_pair_order(PairOrder::Auto);
            for t in [a, da, b, db] {
                s.free(t).unwrap();
            }
        }
    });
}
