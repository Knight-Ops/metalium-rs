//! A grouped product (`Session::matmul_grouped`, `tensor::GroupedProduct`;
//! `docs/guide/mixture-of-experts.md`): `A`'s tile rows are pages of
//! tokens, and page `p` is multiplied by the block of a weight that row `p` of an id tensor names on
//! the card, a mixture-of-experts layer's experts streamed once a page rather than once a token.
//!
//! The claims, against the plain product of each page and its expert's block uploaded alone
//! (`Session::matmul_dram`, the same `[32, K] @ [K, N]` plan) bit for bit:
//! - **Columns** (`gate`/`up`): tile row `p` of the result is page `p` against `B`'s column block
//!   `pid[p]`.
//! - **Rows** (`down`): tile row `p` is page `p` against `B`'s row block `pid[p]`.
//! - FP32 and BFP8 weights; pages sharing an expert, and an expert no page names.
//!
//! Negative controls: the result differs from the pages against block 0 alone (the ids are read),
//! and an id at the weight's block count stops the mover with `DOMAIN` before it reads.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Grouped, Routed};
use tt_tests::kept::runs_again;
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

/// `v` (`[rows, cols]`) on the card in `format`.
fn stored<T: tt_device::Transport>(
    s: &mut Session<T>,
    v: &[f32],
    [rows, cols]: [usize; 2],
    format: TileFormat,
) -> DramTensor {
    let f = s.upload(v, rows, cols).unwrap();
    if format == TileFormat::FP32 {
        return f;
    }
    let w = s
        .store_bfp(&f, BfpFormat::of(format).expect("a BFP format"))
        .unwrap();
    s.free(f).unwrap();
    w
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Rows `r0..r0 + r`, columns `c0..c0 + c` of the row-major `[_, cols]` `v`.
fn sub(v: &[f32], cols: usize, [r0, r]: [usize; 2], [c0, c]: [usize; 2]) -> Vec<f32> {
    (r0..r0 + r)
        .flat_map(|i| v[i * cols + c0..i * cols + c0 + c].to_vec())
        .collect()
}

const EXPERTS: usize = 4;
const BLOCK: usize = 2;
const K: usize = 96;
const N: usize = 64;

/// Each page's plain product against its expert's block alone, stacked.
#[allow(clippy::too_many_arguments)]
fn oracle<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &[f32],
    acols: usize,
    w: &[f32],
    [wr, wc]: [usize; 2],
    pid: &[u32],
    block: usize,
    mode: Routed,
    format: TileFormat,
) -> Vec<f32> {
    let width = block * 32;
    let mut out = Vec::new();
    for (p, &e) in pid.iter().enumerate() {
        let e = e as usize;
        let page = s
            .upload(&a[p * 32 * acols..][..32 * acols], 32, acols)
            .unwrap();
        let (blk, dims) = match mode {
            Routed::Columns => (sub(w, wc, [0, wr], [e * width, width]), [wr, width]),
            Routed::Rows => (sub(w, wc, [e * width, width], [0, wc]), [width, wc]),
        };
        let b = stored(s, &blk, dims, format);
        let c = s
            .matmul_dram(&page, &b, (route(format), Fidelity::HiFi4), 1 << 30)
            .unwrap();
        out.extend(s.download(&c).unwrap());
        for t in [page, b, c] {
            s.free(t).unwrap();
        }
    }
    out
}

fn route(format: TileFormat) -> SrcRoute {
    SrcRoute::edges(TileFormat::FP32, format).unwrap()
}

fn check(mode: Routed, format: TileFormat) {
    check_shape(mode, format, &[2, 0, 2, 3], [BLOCK, K, N]);
}

/// `pid`'s pages against blocks of `block` tiles, `A` `K` wide (`Columns`) and the result `N`
/// wide (`Rows`).
fn check_shape(mode: Routed, format: TileFormat, pid: &[u32], [block, k, n]: [usize; 3]) {
    with_session(|s| {
        let pid = pid.to_vec();
        let pages = pid.len();
        let (acols, [wr, wc]) = match mode {
            Routed::Columns => (k, [k, EXPERTS * block * 32]),
            Routed::Rows => (block * 32, [EXPERTS * block * 32, n]),
        };
        let a = values(11, pages * 32 * acols);
        let w = values(23, wr * wc);
        let at = s.upload(&a, pages * 32, acols).unwrap();
        let wt = stored(s, &w, [wr, wc], format);
        let ids = s.upload_bits(&pid, pages, 1, Elem::I32).unwrap();
        let got = runs_again(s, "a grouped product", |s| {
            s.matmul_grouped(
                &Grouped {
                    a: &at,
                    b: &wt,
                    pid: &ids,
                    block,
                    mode,
                    skip: None,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap()
        });
        let got = s.download(&got).unwrap();
        let want = oracle(s, &a, acols, &w, [wr, wc], &pid, block, mode, format);
        assert_eq!(
            bits(&got),
            bits(&want),
            "{mode:?} {format:?}: each page its block's product"
        );
        // Negative control: every page against block 0 differs, so the ids were read.
        let zero = oracle(
            s,
            &a,
            acols,
            &w,
            [wr, wc],
            &vec![0; pages],
            block,
            mode,
            format,
        );
        assert_ne!(
            bits(&got),
            bits(&zero),
            "{mode:?} {format:?}: the ids moved the reads"
        );
        // An id at the block count stops the mover before it reads.
        let bad = s
            .upload_bits(
                &(0..pages)
                    .map(|p| if p == 1 { EXPERTS as u32 } else { 0 })
                    .collect::<Vec<_>>(),
                pages,
                1,
                Elem::I32,
            )
            .unwrap();
        let refused = s.matmul_grouped(
            &Grouped {
                a: &at,
                b: &wt,
                pid: &bad,
                block,
                mode,
                skip: None,
            },
            Fidelity::HiFi4,
            Elem::F32,
        );
        let refused = refused.and_then(|c| s.download(&c).map(|_| ()));
        assert!(
            refused.is_err(),
            "{mode:?} {format:?}: an id past the blocks is refused"
        );
    });
}

#[test]
fn grouped_columns_fp32() {
    check(Routed::Columns, TileFormat::FP32);
}

#[test]
fn grouped_columns_bfp8() {
    check(Routed::Columns, TileFormat::BFP8);
}

#[test]
fn grouped_rows_fp32() {
    check(Routed::Rows, TileFormat::FP32);
}

#[test]
fn grouped_rows_bfp8() {
    check(Routed::Rows, TileFormat::BFP8);
}

/// More pages than the session's 8 units (a unit's pages one after another, each but its first
/// page's first block waiting for the page before), and several blocks a page (its `A` held
/// across them, `record::GatherFlags::A_RESIDENT`): the layout Inkling 2 Mini's chunks take.
const MANY: [u32; 12] = [3, 0, 0, 1, 2, 2, 2, 3, 1, 0, 3, 3];

#[test]
fn grouped_columns_bfp8_pages_over_units() {
    check_shape(Routed::Columns, TileFormat::BFP8, &MANY, [16, 768, N]);
}

#[test]
fn grouped_rows_bfp8_pages_over_units() {
    check_shape(Routed::Rows, TileFormat::BFP8, &MANY, [24, K, 768]);
}
