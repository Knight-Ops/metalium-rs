//! A routed product: only the blocks of a weight that indices on the card name are read
//! (`Session::matmul_routed`, `tensor::matmul_routed`, `tt_isa::dm::record::GATHER_INDEXED`;
//! `docs/guide/mixture-of-experts.md`): a mixture-of-experts layer's `gate`/`up` (the chosen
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
//! - **Several rows at once** (`tensor::matmul_routed_rows`, `docs/guide/mixture-of-experts.md`): row
//!   `i` of one op over `t` rows is bit for bit the one-row product of row `i` with its own ids row
//!   (and the dense oracle), at 2, 5, 8 and 20 rows, rows sharing experts and the zero block; a
//!   planned trace of a toy layer's three routed products replays new ids as fresh runs, each
//!   product one op (and one packing its rows), not one a row.
//!
//! Negative controls: an id at the weight's block count, or a negative one, stops the mover with
//! `DOMAIN` (code 11) before it reads; each row's output written to the mirrored row's place
//! (`tensor::probe_routed_rows_swapped`) is caught.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Layout, Routed, Routes};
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
        .matmul_dram(a, b, (SrcRoute::Tf32FromFp32, fidelity), 1 << 30)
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
                            &Routes {
                                ids: &di,
                                row,
                                k: 3,
                                block,
                                mode: Routed::Columns,
                            },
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
                            &Routes {
                                ids: &di,
                                row,
                                k,
                                block,
                                mode: Routed::Rows,
                            },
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

/// Several rows' ids (`[20, 3]` of 8 experts, each row ascending as a router's are sorted, so the
/// dense oracle's ascending `K` chain is the routed one's): rows that choose the same experts (0
/// and 1, 2 and 9), experts shared across rows (4 in most), and the zero block (3, all zeros in the
/// weights of [`rows_weight`], as the halves' layout closes each card's half with one) in rows 4,
/// 7, 15, 16 and 19.
const ROWS_IDS: [[u32; 3]; 20] = [
    [1, 4, 7],
    [1, 4, 7],
    [0, 2, 4],
    [5, 6, 7],
    [3, 4, 5],
    [0, 2, 6],
    [1, 4, 7],
    [0, 3, 6],
    [4, 5, 6],
    [0, 2, 4],
    [1, 2, 4],
    [0, 5, 7],
    [2, 6, 7],
    [0, 4, 6],
    [1, 2, 5],
    [0, 1, 3],
    [3, 4, 7],
    [4, 5, 6],
    [0, 1, 2],
    [3, 5, 7],
];

/// The zero block of [`ROWS_IDS`]' weights.
const ZERO_BLOCK: usize = 3;

/// `(first ids row, rows)`: two rows, a ragged five across the face-rows' 16, eight (a prompt
/// chunk's), and twenty (output rows past 16, in faces 2 and 3).
const ROW_CASES: [(usize, usize); 4] = [(0, 2), (13, 5), (3, 8), (0, 20)];

fn rows_ids<T: tt_device::Transport>(s: &mut Session<T>, ids: &[[u32; 3]]) -> DramTensor {
    let flat: Vec<u32> = ids.iter().flatten().copied().collect();
    s.upload_bits(&flat, ids.len(), 3, Elem::I32).unwrap()
}

/// `[rows, cols]` from `seed`, block [`ZERO_BLOCK`] of `block` tiles along `dim` zero, stored in
/// `format` laid as `layout`.
#[allow(clippy::too_many_arguments)]
fn rows_weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    seed: u64,
    [rows, cols]: [usize; 2],
    dim: usize,
    block: usize,
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    let mut v = values(seed, rows * cols);
    let w = 32 * block;
    for r in 0..rows {
        for c in 0..cols {
            if (if dim == 1 { c } else { r }) / w == ZERO_BLOCK {
                v[r * cols + c] = 0.0;
            }
        }
    }
    s.set_column_weights(layout == Layout::ByColumn).unwrap();
    let t = if format == TileFormat::FP32 {
        s.upload(&v, rows, cols).unwrap()
    } else if format == TileFormat::BF16 {
        let half: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        s.upload_bf16_weight(&half, rows, cols).unwrap()
    } else {
        let f = s.upload(&v, rows, cols).unwrap();
        let t = s
            .store_bfp(&f, BfpFormat::of(format).expect("a BFP format"))
            .unwrap();
        s.free(f).unwrap();
        t
    };
    s.set_column_weights(false).unwrap();
    t
}

/// The dense oracle of one row's routed product: `[1, K] @ B` with its chosen blocks picked
/// (columns), or with `A`'s blocks at the chosen places and zeros elsewhere (rows).
#[allow(clippy::too_many_arguments)]
fn dense_row<T: tt_device::Transport>(
    s: &mut Session<T>,
    av: &[f32],
    b: &DramTensor,
    pick: &[u32],
    block: usize,
    experts: usize,
    mode: Routed,
) -> Vec<f32> {
    let w = 32 * block;
    match mode {
        Routed::Columns => {
            let a = s.upload(av, 1, av.len()).unwrap();
            let want = dense(s, &a, b, Fidelity::HiFi4);
            s.free(a).unwrap();
            pick.iter()
                .flat_map(|&e| want[e as usize * w..(e as usize + 1) * w].to_vec())
                .collect()
        }
        Routed::Rows => {
            let mut wide = vec![0.0f32; experts * w];
            for (r, &e) in pick.iter().enumerate() {
                wide[e as usize * w..(e as usize + 1) * w].copy_from_slice(&av[r * w..(r + 1) * w]);
            }
            let a = s.upload(&wide, 1, experts * w).unwrap();
            let want = dense(s, &a, b, Fidelity::HiFi4);
            s.free(a).unwrap();
            want
        }
    }
}

/// The product of rows `row0..row0 + t` at once, and each row's alone (`[1, K]`, ids row
/// `row0 + i`), as bits.
#[allow(clippy::too_many_arguments)]
fn rows_and_alone<T: tt_device::Transport>(
    s: &mut Session<T>,
    av: &[f32],
    t: usize,
    b: &DramTensor,
    di: &DramTensor,
    row0: usize,
    block: usize,
    mode: Routed,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let kdim = av.len() / t;
    let product = |s: &mut Session<T>, a: &DramTensor, row: usize| -> Vec<u32> {
        let c = s
            .matmul_routed(
                a,
                b,
                &Routes {
                    ids: di,
                    row,
                    k: 3,
                    block,
                    mode,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap();
        assert_eq!(c.rows, a.rows, "{mode:?}: the result's rows");
        let v = s.download_bits(&c).unwrap();
        s.free(c).unwrap();
        v
    };
    let a = s.upload(av, t, kdim).unwrap();
    let together = product(s, &a, row0);
    s.free(a).unwrap();
    let alone = (0..t)
        .map(|i| {
            let a = s.upload(&av[i * kdim..(i + 1) * kdim], 1, kdim).unwrap();
            let v = product(s, &a, row0 + i);
            s.free(a).unwrap();
            v
        })
        .collect();
    (together, alone)
}

/// Several rows in one routed op (`Session::matmul_routed` of an `A` of `t` rows,
/// `tensor::matmul_routed_rows`; `docs/guide/mixture-of-experts.md`): row `i` of the result is bit for
/// bit the one-row product of `A`'s row `i` with ids row `row0 + i` (the same jobs), and the dense
/// oracle's, in both modes, for FP32, BF16 and BFP8 weights, rows that choose the same experts and
/// the zero block, at 2, 5 (ragged, across face-row 16 of the ids), 8 and 20 rows (results past row
/// 16). `K` short (a block's columns whole) and long (`gate`/`up` streamed, its `A` held in a slot
/// a job: a unit's next job from another row waits for it, `tensor::matmul_routed_rows`). F32 results
/// only: ttsim refuses the BF16 result's pack (mode `0x105`, ttsim-divergence.md). More jobs than the 8 units in every case: each unit runs several rows' jobs.
#[test]
fn several_rows_at_once_are_each_rows_product_alone_bit_for_bit() {
    with_session(|s| {
        let (block, experts) = (2usize, 8usize);
        let w = 32 * block;
        let di = rows_ids(s, &ROWS_IDS);
        let mut cases = 0;
        for (format, layout, hidden) in [
            (TileFormat::FP32, Layout::Interleaved, 96usize),
            (TileFormat::BF16, Layout::ByColumn, 96),
            (TileFormat::BFP8, Layout::ByColumn, 96),
            (TileFormat::BFP8, Layout::ByColumn, 1024),
        ] {
            for mode in [Routed::Columns, Routed::Rows] {
                let (shape, dim, kdim) = match mode {
                    Routed::Columns => ([hidden, experts * w], 1, hidden),
                    Routed::Rows => ([experts * w, hidden], 0, 3 * w),
                };
                let b = rows_weight(s, 31, shape, dim, block, format, layout);
                for (row0, t) in ROW_CASES {
                    let what = format!("{format:?} {mode:?} K {kdim}, rows {row0}+{t}");
                    let av = values(40 + t as u64, t * kdim);
                    let (together, alone) = rows_and_alone(s, &av, t, &b, &di, row0, block, mode);
                    let n = together.len() / t;
                    let unlike: Vec<usize> = (0..t)
                        .filter(|&i| together[i * n..(i + 1) * n] != alone[i][..])
                        .collect();
                    assert!(
                        unlike.is_empty(),
                        "{what}: rows {unlike:?} unlike each alone"
                    );
                    assert!(together.iter().any(|&v| v != 0), "{what}: a result");
                    for (i, one) in alone.iter().enumerate() {
                        let pick = &ROWS_IDS[row0 + i];
                        let row = &av[i * kdim..(i + 1) * kdim];
                        let oracle = dense_row(s, row, &b, pick, block, experts, mode);
                        assert_eq!(one, &bits(&oracle), "{what}, row {i} {pick:?}: dense");
                    }
                    cases += 1;
                }
                s.free(b).unwrap();
            }
        }
        s.free(di).unwrap();
        println!("MEASURE routed rows: {cases} cases bit for bit each row alone");
    });
}

/// A rows product into fewer columns than a tile (Qwen4's hyper-connections: `[8192, 4]`, every block
/// chosen in order): each row bit for bit its product alone and the dense oracle's, the columns past the
/// weight's never in the result. A columns product of such a weight has no whole block and is refused.
#[test]
fn several_rows_into_a_few_columns_are_each_rows_product_alone_bit_for_bit() {
    with_session(|s| {
        let (block, experts, n) = (2usize, 3usize, 4usize);
        let kdim = 32 * block * experts;
        let di = rows_ids(s, &[[0, 1, 2]; 8]);
        for (format, layout) in [
            (TileFormat::FP32, Layout::Interleaved),
            (TileFormat::BF16, Layout::ByColumn),
            (TileFormat::BFP8, Layout::ByColumn),
        ] {
            // `rows_weight` zeroes block 3, which three blocks do not have.
            let b = rows_weight(s, 33, [kdim, n], 0, block, format, layout);
            for t in [2usize, 3, 7] {
                let what = format!("{format:?} [{t}, {kdim}] @ [{kdim}, {n}]");
                let av = values(60 + t as u64, t * kdim);
                let (together, alone) = rows_and_alone(s, &av, t, &b, &di, 0, block, Routed::Rows);
                assert_eq!(together.len(), t * n, "{what}: the result's size");
                for (i, one) in alone.iter().enumerate() {
                    assert_eq!(&together[i * n..(i + 1) * n], &one[..], "{what}, row {i}");
                    let row = &av[i * kdim..(i + 1) * kdim];
                    let want = dense_row(s, row, &b, &[0, 1, 2], block, experts, Routed::Rows);
                    assert_eq!(one, &bits(&want), "{what}, row {i}: dense");
                }
                assert!(
                    (1..t).all(|i| alone[i] != alone[0]),
                    "{what}: rows alike would hide a swap"
                );
            }
            s.free(b).unwrap();
        }
        let narrow = rows_weight(
            s,
            34,
            [96, n],
            1,
            block,
            TileFormat::FP32,
            Layout::Interleaved,
        );
        let a = s.upload(&values(35, 96), 1, 96).unwrap();
        assert!(
            s.matmul_routed(
                &a,
                &narrow,
                &Routes {
                    ids: &di,
                    row: 0,
                    k: 3,
                    block,
                    mode: Routed::Columns
                },
                Fidelity::HiFi4,
                Elem::F32
            )
            .is_err(),
            "a columns product of {n} columns"
        );
        for t in [a, narrow, di] {
            s.free(t).unwrap();
        }
    });
}

/// **Negative control:** each row's output written to the mirrored row's place
/// (`tensor::probe_routed_rows_swapped`) is caught (the rows choose different experts), in both
/// modes: exactly the mirror of the rows alone. Off again, each row's own.
#[test]
fn a_row_written_to_another_rows_place_is_caught() {
    with_session(|s| {
        let (hidden, block, experts) = (64usize, 2usize, 8usize);
        let w = 32 * block;
        let di = rows_ids(s, &ROWS_IDS);
        for mode in [Routed::Columns, Routed::Rows] {
            let (shape, dim, kdim) = match mode {
                Routed::Columns => ([hidden, experts * w], 1, hidden),
                Routed::Rows => ([experts * w, hidden], 0, 3 * w),
            };
            let b = rows_weight(s, 33, shape, dim, block, TileFormat::BFP8, Layout::ByColumn);
            let (row0, t) = (3, 5);
            let av = values(50, t * kdim);
            let run = |s: &mut Session<_>| rows_and_alone(s, &av, t, &b, &di, row0, block, mode);
            tt_kernels::tensor::probe_routed_rows_swapped(true);
            let (wrong, alone) = run(s);
            tt_kernels::tensor::probe_routed_rows_swapped(false);
            let want: Vec<u32> = alone.concat();
            assert_ne!(
                wrong, want,
                "{mode:?}: rows in each other's places went unseen"
            );
            let mirrored: Vec<u32> = alone.iter().rev().flatten().copied().collect();
            assert_eq!(wrong, mirrored, "{mode:?}: the mirrored rows");
            let (right, _) = run(s);
            assert_eq!(right, want, "{mode:?}: each row's own again");
            s.free(b).unwrap();
        }
        s.free(di).unwrap();
    });
}

/// A toy MoE layer's routed part over `t` rows at once: `gate` and `up` (columns), their product,
/// `down` (rows), plus the residual `x`.
#[allow(clippy::too_many_arguments)]
fn routed_layer<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    gate: &DramTensor,
    up: &DramTensor,
    down: &DramTensor,
    di: &DramTensor,
    block: usize,
) -> DramTensor {
    use tt_kernels::tensor::Eltwise;
    let op = |kind| Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let routed = |s: &mut Session<T>, a: &DramTensor, b: &DramTensor, mode| {
        s.matmul_routed(
            a,
            b,
            &Routes {
                ids: di,
                row: 0,
                k: 3,
                block,
                mode,
            },
            Fidelity::HiFi4,
            Elem::F32,
        )
        .unwrap()
    };
    let g = routed(s, x, gate, Routed::Columns);
    let u = routed(s, x, up, Routed::Columns);
    let h = s.eltwise(op(tt_kernels::kind::MUL), &g, Some(&u)).unwrap();
    let y = routed(s, &h, down, Routed::Rows);
    let out = s.eltwise(op(tt_kernels::kind::ADD), &y, Some(x)).unwrap();
    for t in [g, u, h, y] {
        s.free(t).unwrap();
    }
    out
}

/// A traced capture holding routed products of 8 rows, planned for L1 residency
/// (`Session::set_residency`, `begin_trace_plan_pass` then `begin_trace_planned`), replays new
/// inputs and new ids each replay (chosen on the card, as a router's are) bit for bit as the ops run
/// fresh on them. The routed op is one op of the trace a product, not one a row.
#[test]
fn a_planned_trace_of_several_rows_replays_new_ids_as_fresh_runs() {
    planned_rows([64, 2, 8], false);
}

/// The same of three rows that six of the eight units compute each: a unit reads two of `down`'s packed
/// rows or all, from a holder that reads the same (`residency::Rows::Held`), and no piece is multicast.
#[test]
fn a_planned_trace_holds_each_row_s_packed_row_among_its_own_units() {
    planned_rows([192, 4, 3], true);
}

/// `[hidden, block, rows]`; `grouped` where the plan is to hold a row by group.
fn planned_rows([hidden, block, t]: [usize; 3], grouped: bool) {
    with_session(move |s| {
        let experts = 8usize;
        let w = 32 * block;
        let gate = rows_weight(
            s,
            61,
            [hidden, experts * w],
            1,
            block,
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let up = rows_weight(
            s,
            62,
            [hidden, experts * w],
            1,
            block,
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        let down = rows_weight(
            s,
            63,
            [experts * w, hidden],
            0,
            block,
            TileFormat::BFP8,
            Layout::ByColumn,
        );
        // Each replay its own rows of ids: rows `r..r + 8` of `ROWS_IDS`, and its own `x`.
        let ids_of =
            |r: usize| -> Vec<u32> { ROWS_IDS[r..r + t].iter().flatten().copied().collect() };
        let inputs: Vec<(Vec<f32>, Vec<u32>)> = [0usize, 5, 12, 2]
            .iter()
            .map(|&r| (values(70 + r as u64, t * hidden), ids_of(r)))
            .collect();
        let x = s.upload(&inputs[0].0, t, hidden).unwrap();
        let di = s.upload_bits(&inputs[0].1, t, 3, Elem::I32).unwrap();
        // Fresh.
        let mut fresh = Vec::new();
        for (xv, iv) in &inputs {
            s.write(&x, xv).unwrap();
            s.write_bits(&di, iv).unwrap();
            let out = routed_layer(s, &x, &gate, &up, &down, &di, block);
            fresh.push(bits(&s.download(&out).unwrap()));
            s.free(out).unwrap();
        }
        assert_ne!(fresh[0], fresh[1], "new ids, another result");
        // The fresh rows are each row's layer alone (one-row products), bit for bit.
        let (xv, iv) = &inputs[0];
        let alone: Vec<u32> = (0..t)
            .flat_map(|i| {
                let xi = s
                    .upload(&xv[i * hidden..(i + 1) * hidden], 1, hidden)
                    .unwrap();
                let ii = s
                    .upload_bits(&iv[i * 3..(i + 1) * 3], 1, 3, Elem::I32)
                    .unwrap();
                let o = routed_layer(s, &xi, &gate, &up, &down, &ii, block);
                let v = bits(&s.download(&o).unwrap());
                for x in [o, xi, ii] {
                    s.free(x).unwrap();
                }
                v
            })
            .collect();
        assert_eq!(alone, fresh[0], "each row's layer alone");
        let replays = |s: &mut Session<_>, id, out: &DramTensor| -> Vec<Vec<u32>> {
            let mut got = vec![bits(&s.download(out).unwrap())];
            for (xv, iv) in &inputs[1..] {
                s.write(&x, xv).unwrap();
                s.write_bits(&di, iv).unwrap();
                s.replay(id).unwrap();
                s.sync().unwrap();
                got.push(bits(&s.download(out).unwrap()));
            }
            got
        };
        s.set_residency(tt_kernels::session::RESIDENCY_REGION);
        s.write(&x, &inputs[0].0).unwrap();
        s.write_bits(&di, &inputs[0].1).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let out = routed_layer(s, &x, &gate, &up, &down, &di, block);
        let plain = s.end_trace().unwrap();
        let ops = s.trace_ops(plain).unwrap().len();
        assert_eq!(replays(s, plain, &out), fresh, "the plain trace");
        s.write(&x, &inputs[0].0).unwrap();
        s.write_bits(&di, &inputs[0].1).unwrap();
        // One group's row has at most `HOLDERS` holders.
        let applied = s.probe_last_plan().expect("the plan");
        let by_group = (applied.plan.held.values())
            .filter(|h| h.holders.len() > tt_kernels::residency::HOLDERS)
            .count();
        assert_eq!(by_group > 0, grouped, "{by_group} tensors held by group");
        assert!(
            s.begin_trace_planned().unwrap(),
            "a plan with something resident"
        );
        let planned_out = routed_layer(s, &x, &gate, &up, &down, &di, block);
        let planned = s.end_trace().unwrap();
        assert_eq!(
            replays(s, planned, &planned_out),
            fresh,
            "the planned trace"
        );
        // Three routed products of 8 rows, each one op and one op packing its rows, beside the
        // two element-wise ops: 8 rows a product would be 16 ops a product.
        assert!(ops <= 3 * 2 + 2, "{ops} ops in the trace");
        println!(
            "MEASURE routed rows: a planned trace of 3 routed products of {t} rows, {ops} ops"
        );
        for id in [plain, planned] {
            s.release_trace(id).unwrap();
        }
        for x in [out, planned_out, x, di, gate, up, down] {
            s.free(x).unwrap();
        }
    });
}
