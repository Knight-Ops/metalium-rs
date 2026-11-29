//! T4 step 3 of `docs/plans/tensor-parallelism.md`, dual-chip simulator: the tensor-parallel
//! engine (`burn_tt::tp::TpEngine`) op by op, driven through its `Engine` methods as the Burn
//! server drives them.
//!
//! The claims:
//! * a product of a replicated row (1, 7 or 32 rows) and a weight dealt over the cards
//!   (`place_split`, fused segments each split, ragged ones too) is the same product of the same
//!   weight replicated -- one card's -- bit for bit (fractions), and the host's exact product
//!   (integers); after the parts are stored BFP8 as well;
//! * a transposed replicated table read as a head is dealt by row views, bit for bit the whole
//!   product;
//! * a split weight is read by a product alone: any other op, a download, a second split, a
//!   transposed read and a product of more than 32 rows are refused by name; a gather wider than
//!   the reserve's step grows it;
//! * products over split weights in a trace (a chain through an element-wise op) replay with new
//!   inputs as fresh runs;
//! * the cross-card rule: a freed destination is not a destination again before two more
//!   exchanges. **Negative control** (`tp::probe_reuse_at_once`): reused at once, while card 0 is
//!   held back by a long product, card 1's next gather lands in the slots card 0's consumer has
//!   yet to read, and the consumer's result is wrong.
//!
//! The performance contract's BF16 results cannot run here (ttsim packs no BF16): its gate is
//! silicon's (`silicon_tp_decode`).

#![cfg(not(feature = "silicon"))]

use burn_tt::tp::TpEngine;
use burn_tt::{BufferId, Engine, InputPayload, OutputKind, OutputPayload};
use tt_device::Device;
use tt_isa::eth::Ethernet;
use tt_kernels::link::Link;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_tests::tp::{fractions, host_matmul, integers};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type E<'a> = TpEngine<LibTtsim<'a>>;

fn with_engine(tiles: usize, reserve: usize, f: impl FnOnce(&mut E<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(tiles),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions = sessions.try_into().ok().unwrap();
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        let mut engine = TpEngine::new(
            mesh,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            reserve,
        )
        .unwrap();
        f(&mut engine);
    }) {
        panic!("{e}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A weight uploaded twice: replicated (one card's product) and dealt over `segments`.
fn weight(e: &mut E<'_>, w: &[f32], k: usize, segments: &[usize]) -> (BufferId, BufferId) {
    let n: usize = segments.iter().sum();
    let rep = e.upload(w, k, n).unwrap();
    let split = e.upload(w, k, n).unwrap();
    e.place_split(split, 1, segments).unwrap();
    (rep, split)
}

fn product(e: &mut E<'_>, a: BufferId, b: BufferId) -> Vec<f32> {
    let (c, _) = e.matmul_dram(a, false, b, false).unwrap();
    let v = e.download(c).unwrap();
    e.free(c);
    v
}

#[test]
fn split_products_are_the_replicated_product() {
    with_engine(12, 1024, |e| {
        for (m, k, segments) in [
            (1usize, 1024usize, vec![256usize, 128, 128]),
            (7, 256, vec![96, 64, 100]),
            (32, 256, vec![512]),
        ] {
            let n: usize = segments.iter().sum();
            let what = format!("[{m}, {k}] @ [{k}, {n}] in segments {segments:?}");
            // Fractions against the replicated weight; integers against the host too.
            for exact in [false, true] {
                let (a, w) = match exact {
                    false => (fractions(1, m * k), fractions(2, k * n)),
                    true => (integers(3, m * k), integers(4, k * n)),
                };
                let x = e.upload(&a, m, k).unwrap();
                let (rep, split) = weight(e, &w, k, &segments);
                let one = product(e, x, rep);
                let got = product(e, x, split);
                assert_eq!(
                    bits(&got),
                    bits(&one),
                    "{what}, exact {exact}: against one card"
                );
                if exact {
                    assert_eq!(
                        bits(&got),
                        bits(&host_matmul(&a, &w, m, k, n)),
                        "{what}: against the host"
                    );
                }
                // Stored BFP8, part by part and whole: the same products.
                let fmt = Some(tt_kernels::bfp::BfpFormat::Bfp8);
                let (rep8, _) = e.cast_bfp(rep, fmt).unwrap();
                let (split8, _) = e.cast_bfp(split, fmt).unwrap();
                let one = product(e, x, rep8);
                let got = product(e, x, split8);
                assert_eq!(bits(&got), bits(&one), "{what}, exact {exact}: BFP8");
                for b in [x, rep, split, rep8, split8] {
                    e.free(b);
                }
            }
        }
    });
}

/// `silicon_tp_decode`'s negative control in small: card 1's half of a dealt weight corrupted
/// (`tp::probe_perturb_next_split`) changes the product, stored F32 and stored BFP8 after it is
/// dealt (a model's order: dealt, then cast), and only the columns of card 1's first part.
#[test]
fn a_corrupted_half_changes_the_product_in_every_stored_format() {
    with_engine(12, 1024, |e| {
        let (m, k, segments) = (1usize, 256usize, vec![128usize, 64, 64]);
        let n: usize = segments.iter().sum();
        let (a, w) = (fractions(5, m * k), fractions(6, k * n));
        let x = e.upload(&a, m, k).unwrap();
        let (rep, good) = weight(e, &w, k, &segments);
        burn_tt::tp::probe_perturb_next_split();
        let (_, bad) = weight(e, &w, k, &segments);
        let fmt = Some(tt_kernels::bfp::BfpFormat::Bfp8);
        let (good8, _) = e.cast_bfp(good, fmt).unwrap();
        let (bad8, _) = e.cast_bfp(bad, fmt).unwrap();
        // Card 1's first part: the second half of the first segment.
        let (c0, cw) = burn_tt::tp::deal(&segments, 1)[0];
        let card1: Vec<usize> = (c0..c0 + cw).collect();
        for (what, good, bad) in [("F32", good, bad), ("BFP8", good8, bad8)] {
            let (g, b) = (product(e, x, good), product(e, x, bad));
            for j in 0..n {
                if card1.contains(&j) {
                    assert_eq!(b[j], 2.0 * g[j], "{what}: column {j} doubled");
                } else {
                    assert_eq!(
                        b[j].to_bits(),
                        g[j].to_bits(),
                        "{what}: column {j} untouched"
                    );
                }
            }
            assert_ne!(bits(&b), bits(&g), "{what}: the corruption seen");
        }
        for b in [x, rep, good, bad, good8, bad8] {
            e.free(b);
        }
    });
}

#[test]
fn a_tied_head_is_dealt_by_row_views() {
    with_engine(12, 1024, |e| {
        let (v, h) = (burn_tt::tp::TRANSPOSED_SPLIT_MIN + 96, 256);
        let table = e.upload(&fractions(10, v * h), v, h).unwrap();
        let x = e.upload(&fractions(11, h), 1, h).unwrap();
        let before = e.exchanges();
        let (c, dims) = e.matmul_dram(x, false, table, true).unwrap();
        assert_eq!(dims, [1, v]);
        assert_eq!(e.exchanges(), before + 1, "the head was dealt and gathered");
        let got = e.download(c).unwrap();
        burn_tt::tp::probe_whole_products(true);
        let (w, _) = e.matmul_dram(x, false, table, true).unwrap();
        burn_tt::tp::probe_whole_products(false);
        assert_eq!(
            e.exchanges(),
            before + 1,
            "the whole product gathered nothing"
        );
        assert_eq!(bits(&got), bits(&e.download(w).unwrap()));
    });
}

#[test]
fn a_split_weight_is_read_by_a_product_alone() {
    with_engine(4, 16, |e| {
        let (k, n) = (64, 128);
        let w = e.upload(&fractions(20, k * n), k, n).unwrap();
        e.place_split(w, 1, &[n]).unwrap();
        let named = |r: Result<(BufferId, [usize; 2]), burn_tt::TtError>, what: &str| {
            let err = r.err().unwrap_or_else(|| panic!("{what}: not refused"));
            assert!(
                err.to_string().contains("split over the cards"),
                "{what}: {err}"
            );
        };
        named(
            e.eltwise(tt_kernels::kind::ADD_SCALAR, 1.0, w, None),
            "an element-wise op",
        );
        named(e.sum_rows(w), "a reduction");
        assert!(e.download(w).is_err(), "a download");
        assert!(e.place_split(w, 1, &[n]).is_err(), "a second split");
        let other = e.upload(&fractions(21, k * n), k, n).unwrap();
        assert!(
            e.place_split(other, 1, &[64, 32]).is_err(),
            "segments short of the columns"
        );
        assert!(e.place_split(other, 0, &[k]).is_err(), "along the rows");
        let x = e.upload(&fractions(22, k), 1, k).unwrap();
        named(e.matmul_dram(w, false, x, false), "a split `A`");
        assert!(
            e.matmul_dram(x, false, w, true).is_err(),
            "a split weight transposed"
        );
        let tall = e.upload(&fractions(23, 33 * k), 33, k).unwrap();
        assert!(e.matmul_dram(tall, false, w, false).is_err(), "33 rows");
        // A gather wider than the reserve's step (16 tiles) grows it.
        let wide = e.upload(&fractions(24, k * 1024), k, 1024).unwrap();
        e.place_split(wide, 1, &[1024]).unwrap();
        let (g, dims) = e.matmul_dram(x, false, wide, false).unwrap();
        assert_eq!(dims, [1, 1024]);
        e.download(g).unwrap();
        // The engine still works after the refusals.
        let (c, _) = e.matmul_dram(x, false, w, false).unwrap();
        e.download(c).unwrap();
    });
}

#[test]
fn traced_split_products_replay_as_fresh_runs() {
    with_engine(12, 1024, |e| {
        let (k, n) = (1024, 1024);
        let ws = [integers(30, k * n), integers(31, k * n)];
        let mut split = Vec::new();
        for w in &ws {
            let id = e.upload(w, k, n).unwrap();
            e.place_split(id, 1, &[512, 512]).unwrap();
            split.push(id);
        }
        let x = e.upload(&integers(32, k), 1, k).unwrap();
        e.begin_trace().unwrap();
        let (y1, _) = e.matmul_dram(x, false, split[0], false).unwrap();
        // Scaled down so the second product stays exact in TF32: 2^-6 is exact.
        let (h, _) = e
            .eltwise(tt_kernels::kind::MUL_SCALAR, 1.0 / 64.0, y1, None)
            .unwrap();
        let (y2, _) = e.matmul_dram(h, false, split[1], false).unwrap();
        let trace = e.end_trace().unwrap();
        for round in 0..3u64 {
            let a = integers(40 + round, k);
            let run = e
                .run_generic_trace(
                    trace,
                    &[(x, InputPayload::F32(a.clone()))],
                    &[(y1, OutputKind::F32), (y2, OutputKind::F32)],
                )
                .unwrap();
            let want1 = host_matmul(&a, &ws[0], 1, k, n);
            let hh: Vec<f32> = want1.iter().map(|v| v / 64.0).collect();
            let want2 = host_matmul(&hh, &ws[1], 1, k, n);
            let got: Vec<Vec<f32>> = run
                .outputs
                .into_iter()
                .map(|o| match o {
                    OutputPayload::F32(v) => v,
                    _ => panic!("F32 outputs"),
                })
                .collect();
            assert_eq!(
                bits(&got[0]),
                bits(&want1),
                "round {round}: the first product"
            );
            assert_eq!(bits(&got[1]), bits(&want2), "round {round}: the second");
        }
        e.release_trace(trace);
    });
}

/// Card 0 held back by a long product, card 1 runs on to the next gather. Returns whether the
/// consumer of the first gather, issued on card 0 behind the long product, read it intact.
fn consumer_reads_intact(e: &mut E<'_>) -> bool {
    let (k, n) = (1024, 512);
    let w = e.upload(&integers(50, k * n), k, n).unwrap();
    e.place_split(w, 1, &[n]).unwrap();
    let (a1, a2) = (integers(51, k), integers(52, k));
    let x1 = e.upload(&a1, 1, k).unwrap();
    let x2 = e.upload(&a2, 1, k).unwrap();
    e.mesh().sync().unwrap();
    let (y1, _) = e.matmul_dram(x1, false, w, false).unwrap();
    // Card 0 busy for a while.
    let s = e.mesh().card(0);
    // A long `K` over few columns: few lists to enqueue (the host does not wait for room), much
    // to compute.
    let la = s.upload(&fractions(53, 16384), 1, 16384).unwrap();
    let lb = s.upload(&fractions(54, 16384 * 384), 16384, 384).unwrap();
    let long = s
        .matmul_dram(
            &la,
            false,
            &lb,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap();
    // The consumer (`y1 + 0`), then the gather freed and the next one made.
    let (c1, _) = e
        .eltwise(tt_kernels::kind::ADD_SCALAR, 0.0, y1, None)
        .unwrap();
    e.free(y1);
    let (y2, _) = e.matmul_dram(x2, false, w, false).unwrap();
    let got = e.download(c1).unwrap();
    let _ = e.download(y2).unwrap();
    let s = e.mesh().card(0);
    for t in [la, lb, long] {
        s.free(t).unwrap();
    }
    bits(&got) == bits(&host_matmul(&a1, &integers(50, k * n), 1, k, n))
}

#[test]
fn a_freed_destination_waits_two_exchanges() {
    with_engine(12, 1024, |e| {
        assert!(consumer_reads_intact(e), "with the rule");
    });
    let control = std::panic::catch_unwind(|| {
        with_engine(12, 1024, |e| {
            burn_tt::tp::probe_reuse_at_once(true);
            assert!(consumer_reads_intact(e), "reused at once");
        })
    });
    assert!(
        control.is_err(),
        "a destination reused at once was read intact: the staging does not race"
    );
}
