//! A routed product: only the blocks of a weight that indices on the card name are read
//! (`Session::matmul_routed`, `tensor::matmul_routed`, `tt_isa::dm::record::GATHER_INDEXED`;
//! `docs/completed-plans/sparse-moe.md` phases 2-3): a mixture-of-experts layer's `gate`/`up` (the chosen
//! column blocks of `[K, experts block]`) and its `down` (the chosen row blocks of
//! `[experts block, N]`), inside the mover, from the router's top-k ids where they lie.
//!
//! The claims, against the dense product (`Session::matmul_dram` over the whole weight) bit for bit:
//! - **Columns:** block `r` of the routed result is the dense product's block `ids[r]`, each output
//!   column's `K` chain the same.
//! - **Rows:** the routed result is the dense product of the row whose block `ids[r]` holds `A`'s
//!   block `r` and whose other blocks are zero: the same `K` chain, the unchosen blocks' exact
//!   zeros left out.
//! - For FP32, BF16, BFP8 and BFP4 weights, interleaved and laid by column (the decode layout), at
//!   HiFi4 and LoFi (`Fidelity::Lo`); the ids from rows 0, 5 and 17 of an ids tensor (its face-row offsets).
//!
//! - **Several in one op** (`Session::matmul_routed_many`, 2026-11-27: a layer's `gate` and `up`, `A`
//!   packed once, one launch, one result with the products side by side): each product's columns
//!   (and a `cols_view` of them) its own routed product's, bit for bit, in both modes and every
//!   format above; matrices of different shapes or formats refused.
//!
//! Negative control: an id at the weight's block count, or a negative one, stops the mover with
//! `DOMAIN` (code 11) before it reads.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Layout, Routed};
use tt_ttsim::fork_scope;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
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
            TileChoice::Count(8),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `[rows, cols]` from `seed` stored in `format`, laid as `layout` (by column where it fills
/// every channel's region).
fn weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    seed: u64,
    [rows, cols]: [usize; 2],
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    s.set_column_weights(layout == Layout::ByColumn).unwrap();
    let v = values(seed, rows * cols);
    let w = if format == TileFormat::FP32 {
        s.upload(&v, rows, cols).unwrap()
    } else if format == TileFormat::BF16 {
        let half: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        s.upload_bf16_weight(&half, rows, cols).unwrap()
    } else {
        let f = s.upload(&v, rows, cols).unwrap();
        let w = s
            .store_bfp(&f, BfpFormat::of(format).expect("a BFP format"))
            .unwrap();
        s.free(f).unwrap();
        w
    };
    s.set_column_weights(false).unwrap();
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Ids `[20, k]`: row `q` holds `chosen[q % chosen.len()]`.
fn ids<T: tt_device::Transport>(s: &mut Session<T>, chosen: &[Vec<u32>]) -> DramTensor {
    let k = chosen[0].len();
    let rows: Vec<u32> = (0..20)
        .flat_map(|q| chosen[q % chosen.len()].clone())
        .collect();
    s.upload_bits(&rows, 20, k, Elem::I32).unwrap()
}

fn dense<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    fidelity: Fidelity,
) -> Vec<f32> {
    let c = s
        .matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            fidelity,
            1 << 30,
        )
        .unwrap();
    let v = s.download(&c).unwrap();
    s.free(c).unwrap();
    v
}

fn formats() -> [(TileFormat, Layout); 6] {
    [
        (TileFormat::FP32, Layout::Interleaved),
        (TileFormat::BF16, Layout::ByColumn),
        (TileFormat::BFP8, Layout::ByColumn),
        (TileFormat::BFP8, Layout::Interleaved),
        (TileFormat::BFP4, Layout::ByColumn),
        (TileFormat::BFP4, Layout::Interleaved),
    ]
}

/// Columns: `[1, 96] @ [96, 8 blocks of 2 tiles]`, three blocks chosen.
#[test]
fn a_routed_product_s_column_blocks_are_the_dense_product_s_chosen_blocks() {
    with_session(|s| {
        let (kdim, block, experts) = (96usize, 2usize, 8usize);
        let n = experts * block * 32;
        let chosen = vec![vec![1u32, 4, 7], vec![0, 2, 3], vec![5, 6, 7]];
        let di = ids(s, &chosen);
        for (format, layout) in formats() {
            let b = weight(s, 3, [kdim, n], format, layout);
            let a = s.upload(&values(5, kdim), 1, kdim).unwrap();
            for fidelity in [Fidelity::HiFi4, Fidelity::Lo] {
                let want = dense(s, &a, &b, fidelity);
                for row in [0usize, 5, 17] {
                    let pick = &chosen[row % chosen.len()];
                    let c = s
                        .matmul_routed(
                            &a,
                            &b,
                            &di,
                            [row, 3],
                            block,
                            Routed::Columns,
                            fidelity,
                            Elem::F32,
                        )
                        .unwrap();
                    let got = s.download(&c).unwrap();
                    s.free(c).unwrap();
                    let w = 32 * block;
                    let expect: Vec<f32> = pick
                        .iter()
                        .flat_map(|&e| want[e as usize * w..(e as usize + 1) * w].to_vec())
                        .collect();
                    assert_eq!(
                        bits(&got),
                        bits(&expect),
                        "{format:?} {layout:?} {fidelity:?}, ids row {row} {pick:?}"
                    );
                }
            }
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
        s.free(di).unwrap();
    });
}

/// Rows: `[1, 3 blocks] @ [8 blocks of 4 tiles, 256]` against the dense product of the row with
/// `A`'s blocks at the chosen places and zeros elsewhere.
#[test]
fn a_routed_product_s_row_blocks_are_the_dense_product_with_zeros_elsewhere() {
    with_session(|s| {
        let (block, experts, n, k) = (4usize, 8usize, 256usize, 3usize);
        let w = 32 * block;
        let chosen = vec![vec![1u32, 4, 7], vec![0, 2, 3], vec![5, 6, 7]];
        let di = ids(s, &chosen);
        let av = values(9, k * w);
        let a = s.upload(&av, 1, k * w).unwrap();
        for (format, layout) in formats() {
            let b = weight(s, 11, [experts * w, n], format, layout);
            for fidelity in [Fidelity::HiFi4, Fidelity::Lo] {
                for row in [0usize, 5, 17] {
                    let pick = &chosen[row % chosen.len()];
                    let mut wide = vec![0.0f32; experts * w];
                    for (r, &e) in pick.iter().enumerate() {
                        wide[e as usize * w..(e as usize + 1) * w]
                            .copy_from_slice(&av[r * w..(r + 1) * w]);
                    }
                    let aw = s.upload(&wide, 1, experts * w).unwrap();
                    let want = dense(s, &aw, &b, fidelity);
                    s.free(aw).unwrap();
                    let c = s
                        .matmul_routed(
                            &a,
                            &b,
                            &di,
                            [row, k],
                            block,
                            Routed::Rows,
                            fidelity,
                            Elem::F32,
                        )
                        .unwrap();
                    let got = s.download(&c).unwrap();
                    s.free(c).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{format:?} {layout:?} {fidelity:?}, ids row {row} {pick:?}"
                    );
                }
            }
            s.free(b).unwrap();
        }
        s.free(a).unwrap();
        s.free(di).unwrap();
    });
}

/// Two routed products of one row in one op, each its own product's: `[1, 96] @ [96, 8 blocks of 2
/// tiles]` (columns) and `[1, 3 blocks] @ [8 blocks of 4 tiles, 256]` (rows), two weights of a
/// format each.
#[test]
fn routed_products_in_one_op_are_each_their_own() {
    with_session(|s| {
        let chosen = vec![vec![1u32, 4, 7], vec![0, 2, 3], vec![5, 6, 7]];
        let di = ids(s, &chosen);
        for (mode, [kdim, n], block, k) in [
            (Routed::Columns, [96usize, 8 * 2 * 32], 2usize, 3usize),
            (Routed::Rows, [8 * 4 * 32, 256], 4, 3),
        ] {
            let alen = match mode {
                Routed::Columns => kdim,
                Routed::Rows => k * block * 32,
            };
            let a = s.upload(&values(5, alen), 1, alen).unwrap();
            for (format, layout) in formats() {
                let b0 = weight(s, 3, [kdim, n], format, layout);
                let b1 = weight(s, 4, [kdim, n], format, layout);
                for fidelity in [Fidelity::HiFi4, Fidelity::Lo] {
                    for row in [0usize, 17] {
                        let what = format!("{mode:?} {format:?} {layout:?} {fidelity:?} row {row}");
                        let one = |s: &mut Session<_>, b: &DramTensor| {
                            let c = s
                                .matmul_routed(
                                    &a,
                                    b,
                                    &di,
                                    [row, k],
                                    block,
                                    mode,
                                    fidelity,
                                    Elem::F32,
                                )
                                .unwrap();
                            let v = s.download(&c).unwrap();
                            s.free(c).unwrap();
                            v
                        };
                        let want = [one(s, &b0), one(s, &b1)];
                        let both = s
                            .matmul_routed_many(
                                &a,
                                &[&b0, &b1],
                                &di,
                                [row, k],
                                block,
                                mode,
                                fidelity,
                                Elem::F32,
                            )
                            .unwrap();
                        let n = want[0].len();
                        assert_eq!([both.rows, both.cols], [1, 2 * n], "{what}");
                        let got = s.download(&both).unwrap();
                        for j in 0..2 {
                            assert_eq!(
                                bits(&got[j * n..(j + 1) * n]),
                                bits(&want[j]),
                                "{what}: product {j}"
                            );
                            // Its columns as a view read as the product alone.
                            let v = both.cols_view(j * n, n).unwrap();
                            assert_eq!(
                                bits(&s.download(&v).unwrap()),
                                bits(&want[j]),
                                "{what}: view {j}"
                            );
                        }
                        s.free(both).unwrap();
                    }
                }
                s.free(b0).unwrap();
                s.free(b1).unwrap();
            }
            s.free(a).unwrap();
        }
        // Matrices of another shape or format in one op: refused before anything runs.
        let a = s.upload(&values(5, 96), 1, 96).unwrap();
        let b0 = weight(s, 3, [96, 8 * 64], TileFormat::BFP8, Layout::ByColumn);
        let b1 = weight(s, 4, [96, 8 * 64], TileFormat::BFP4, Layout::ByColumn);
        let b2 = weight(s, 5, [96, 4 * 64], TileFormat::BFP8, Layout::ByColumn);
        for other in [&b1, &b2] {
            let err = s
                .matmul_routed_many(
                    &a,
                    &[&b0, other],
                    &di,
                    [0, 3],
                    2,
                    Routed::Columns,
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap_err();
            assert!(err.to_string().contains("one shape and format"), "{err}");
        }
        for t in [a, b0, b1, b2, di] {
            s.free(t).unwrap();
        }
    });
}

/// An id at the block count, or negative: `DOMAIN` before a read, on the mover's part of a routed
/// product alone (`Session::probe_gather_indexed`: the product's kernel would wait for the reads the
/// refusal leaves out). A valid id first, in both modes, so the refusal is the id's.
#[test]
fn an_id_outside_the_weight_s_blocks_is_domain() {
    for (invalid, mode) in [
        (8u32, Routed::Columns),
        (u32::MAX, Routed::Columns),
        (0x8000_0000, Routed::Columns),
        (8, Routed::Rows),
    ] {
        with_session(|s| {
            let b = match mode {
                Routed::Columns => weight(s, 3, [64, 8 * 32], TileFormat::BFP8, Layout::ByColumn),
                Routed::Rows => weight(s, 3, [8 * 32, 256], TileFormat::BFP8, Layout::ByColumn),
            };
            let di = s.upload_bits(&[0, 7, invalid], 1, 3, Elem::I32).unwrap();
            for r in [0usize, 1] {
                s.probe_gather_indexed(&b, &di, [0, r], 1, mode).unwrap();
                s.sync()
                    .unwrap_or_else(|e| panic!("{mode:?}: the valid id {r}: {e}"));
            }
            s.probe_gather_indexed(&b, &di, [0, 2], 1, mode).unwrap();
            let err = s.sync().unwrap_err();
            assert!(
                err.to_string().contains("code 11"),
                "{mode:?}, id {invalid:#x}: {err}"
            );
        });
    }
}

/// Through Burn: `burn_tt::matmul_routed_pair` hands out its one result's halves as views, each
/// bit for bit `burn_tt::matmul_routed` of its matrix, and an element-wise op reads both views
/// as it reads the two products (`[1, 64] @ [64, 6 blocks of 2 tiles]`, F32 weights).
#[test]
fn the_pair_through_burn_is_the_two_products() {
    use burn::tensor::{Int, Tensor, TensorData};
    use burn_tt::TtBackend;
    tt_tests::burn_device::with_device(tt_tests::burn_device::Config::default(), |d| {
        let (kdim, block, experts, k) = (64usize, 2usize, 6usize, 3usize);
        let n = experts * block * 32;
        let f = |seed: u64, r: usize, c: usize| {
            Tensor::<TtBackend, 2>::from_data(TensorData::new(values(seed, r * c), [r, c]), &d)
                .to_device(&d)
        };
        let a = f(5, 1, kdim);
        let (b0, b1) = (f(3, kdim, n), f(4, kdim, n));
        let ids = Tensor::<TtBackend, 2, Int>::from_data(
            TensorData::new(vec![0i32, 2, 5, 1, 3, 4], [2, k]),
            &d,
        )
        .add_scalar(0);
        let data = |t: Tensor<TtBackend, 2>| bits(&t.into_data().to_vec::<f32>().unwrap());
        for row in [0usize, 1] {
            let one = |b: &Tensor<TtBackend, 2>| {
                burn_tt::matmul_routed(&a, b, &ids, [row, k], block, Routed::Columns).unwrap()
            };
            let (w0, w1) = (one(&b0), one(&b1));
            let [g, u] =
                burn_tt::matmul_routed_pair(&a, [&b0, &b1], &ids, [row, k], block, Routed::Columns)
                    .expect("the pair");
            assert_eq!(data(g.clone()), data(w0.clone()), "row {row}: the first");
            assert_eq!(data(u.clone()), data(w1.clone()), "row {row}: the second");
            assert_eq!(
                data(g * u),
                data(w0 * w1),
                "row {row}: read by an element-wise op"
            );
        }
    });
}
