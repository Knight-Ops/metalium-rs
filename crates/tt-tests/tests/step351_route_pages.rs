//! A grouped mixture-of-experts layer's route table (slice 9, S9.1, `Session::route_pages`,
//! `tt_kernels::route`; `docs/plans/inkling-codesign-loop/slice-9-grouped-experts.md`): a chunk's
//! picks counting-sorted by expert into pages of up to 32, on the card.
//!
//! The claims, against a plain-Rust counting sort written here (exact integers, compared equal):
//! - `page_ids`, `page_rows`, `page_picks` and `slot_of` are the model's, word for word, for
//!   random routings on two cards' halves (`E` 64, ids `E` off the card) and on one card (`E`
//!   128, no zero block), every on-card pick on one expert, every pick off the card, empty
//!   experts, `t` not a multiple of 4 and `t` 1.
//! - The capacity's last page is always unused, so the sentinel slot `32 P - 1` is no pick's.
//! - **It replays**: a captured table, replayed over other ids written in place, is theirs.
//! - **It composes**: `select_rows` of `x` by `page_rows` gathers each page's tokens, and the
//!   grouped product of those pages by `page_ids` is the product of the model's pages, bit for
//!   bit.
//!
//! Negative controls: the model with each expert's picks in reverse order, and the model with one
//! page fewer of capacity, disagree with the card (so the gate can fail on order and capacity).
//!
//! `route_pages_cost` (ignored; run by hand) prints the ops and mover entries a captured table
//! takes at `t` 32, 128 and 1,024.

use tt_kernels::matmul::Fidelity;
use tt_kernels::route::{RouteShape, Unused};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{Elem, Routed};
use tt_ttsim::fork_scope;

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

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// `k` distinct values of `pool`, ascending.
    fn pick(&mut self, pool: &[u32], k: usize) -> Vec<u32> {
        let mut pool = pool.to_vec();
        let mut out = Vec::new();
        for _ in 0..k {
            let i = self.next() as usize % pool.len();
            out.push(pool.swap_remove(i));
        }
        out.sort_unstable();
        out
    }
}

/// A chunk's local ids `[t, k]`, each row ascending: `k` distinct experts of `global` drawn from
/// `pool`, an id at or past `e` (another card's) written `e`.
fn routing(seed: u64, t: usize, k: usize, e: usize, pool: &[u32]) -> Vec<u32> {
    let mut rng = Rng(seed | 1);
    (0..t)
        .flat_map(|_| {
            let mut row: Vec<u32> = rng
                .pick(pool, k)
                .into_iter()
                .map(|x| x.min(e as u32))
                .collect();
            row.sort_unstable();
            row
        })
        .collect()
}

/// The route table, as the host counts it: picks bucketed by expert in flat order, each bucket
/// cut into pages of 32, pages in ascending expert. `reversed` puts each expert's picks in
/// reverse order and `short` takes one page fewer of capacity: the negative controls.
#[derive(Debug, PartialEq, Eq)]
struct Table {
    page_ids: Vec<u32>,
    page_rows: Vec<u32>,
    page_picks: Vec<u32>,
    slot_of: Vec<u32>,
}

fn model(ids: &[u32], shape: RouteShape, reversed: bool, short: bool) -> Table {
    let (t, k, e) = (shape.tokens, shape.k, shape.experts);
    let n = t * k;
    // Slots a page, `32 G`.
    let w = 32 * shape.page_tiles;
    let p = n.div_ceil(w) + e - usize::from(short);
    let mut bucket = vec![Vec::new(); e];
    for (r, &id) in ids.iter().enumerate() {
        if (id as usize) < e {
            bucket[id as usize].push(r);
        }
    }
    let unused = match shape.unused {
        Unused::ZeroBlock => e,
        Unused::LastExpert => e - 1,
    } as u32;
    let mut table = Table {
        page_ids: vec![unused; p],
        page_rows: vec![0; w * p],
        page_picks: vec![n as u32; w * p],
        slot_of: vec![(w * p - 1) as u32; n],
    };
    let mut page = 0;
    for (x, picks) in bucket.iter_mut().enumerate() {
        if reversed {
            picks.reverse();
        }
        for chunk in picks.chunks(w) {
            table.page_ids[page] = x as u32;
            for (i, &r) in chunk.iter().enumerate() {
                let slot = w * page + i;
                table.page_rows[slot] = (r / k) as u32;
                table.page_picks[slot] = r as u32;
                table.slot_of[r] = slot as u32;
            }
            page += 1;
        }
    }
    if !short {
        assert!(page < p, "the last page is used: {page} of {p}");
    }
    table
}

fn device_table<T: tt_device::Transport>(
    s: &mut Session<T>,
    pages: &tt_kernels::route::RoutePages,
) -> Table {
    Table {
        page_ids: s.download_bits(&pages.page_ids).unwrap(),
        page_rows: s.download_bits(&pages.page_rows).unwrap(),
        page_picks: s.download_bits(&pages.page_picks).unwrap(),
        slot_of: s.download_bits(&pages.slot_of).unwrap(),
    }
}

fn two_cards(t: usize) -> RouteShape {
    RouteShape {
        tokens: t,
        k: 8,
        experts: 64,
        unused: Unused::ZeroBlock,
        page_tiles: 1,
    }
}

fn one_card(t: usize) -> RouteShape {
    RouteShape {
        tokens: t,
        k: 8,
        experts: 128,
        unused: Unused::LastExpert,
        page_tiles: 1,
    }
}

/// Each case's table on the card equals the model's, and its negative controls differ.
fn check(cases: &[(&str, RouteShape, Vec<u32>)]) {
    with_session(|s| {
        for (what, shape, ids) in cases {
            let plan = s.route_plan(*shape).unwrap();
            let dev = s
                .upload_bits(ids, shape.tokens, shape.k, Elem::I32)
                .unwrap();
            let pages = s.route_pages(&dev, &plan).unwrap();
            let got = device_table(s, &pages);
            let want = model(ids, *shape, false, false);
            assert_eq!(got.page_ids, want.page_ids, "{what}: page ids");
            assert_eq!(got.page_rows, want.page_rows, "{what}: page rows");
            assert_eq!(got.page_picks, want.page_picks, "{what}: page picks");
            assert_eq!(got.slot_of, want.slot_of, "{what}: slots");
            // The capacity's last page is unused: the sentinel slot is no pick's.
            let last = shape.pages() - 1;
            let w = 32 * shape.page_tiles;
            assert_eq!(
                want.page_rows[w * last..],
                vec![0; w],
                "{what}: last page unused"
            );
            // Used pages first: what `GroupedPages::skip` spares lies evenly over the units.
            let used = got
                .page_ids
                .iter()
                .position(|&id| id >= shape.experts as u32);
            if shape.unused == Unused::ZeroBlock {
                let used = used.expect("an unused page");
                assert!(
                    got.page_ids[used..]
                        .iter()
                        .all(|&id| id == shape.experts as u32),
                    "{what}: unused pages last"
                );
            }
            // Negative controls, where they can tell (an expert with two picks; a short table
            // differs in length always).
            let reversed = model(ids, *shape, true, false);
            if reversed != want {
                assert_ne!(got, reversed, "{what}: within-expert order is read");
            }
            assert_ne!(
                got,
                model(ids, *shape, false, true),
                "{what}: capacity off by one"
            );
            s.free_route_pages(pages).unwrap();
            s.free(dev).unwrap();
            s.free_route_plan(plan).unwrap();
        }
    });
}

fn global(n: u32) -> Vec<u32> {
    (0..n).collect()
}

#[test]
fn random_routings_on_two_cards_and_one() {
    check(&[
        (
            "two cards, 32 tokens",
            two_cards(32),
            routing(1, 32, 8, 64, &global(128)),
        ),
        (
            "two cards, 128 tokens",
            two_cards(128),
            routing(2, 128, 8, 64, &global(128)),
        ),
        (
            "one card, 64 tokens",
            one_card(64),
            routing(3, 64, 8, 128, &global(128)),
        ),
    ]);
}

/// Pages of 2, 4 and 8 tile rows (`docs/plans/operand-reuse.md` R2): an expert's picks filling
/// several, one, and part of one.
#[test]
fn pages_of_several_tile_rows() {
    let of = |shape: RouteShape, page_tiles| RouteShape {
        page_tiles,
        ..shape
    };
    let one_expert: Vec<u32> = (0..96)
        .flat_map(|_| [5, 64, 64, 64, 64, 64, 64, 64])
        .collect();
    check(&[
        (
            "two rows a page",
            of(two_cards(128), 2),
            routing(21, 128, 8, 64, &global(128)),
        ),
        (
            "four rows a page, few experts",
            of(two_cards(96), 4),
            routing(22, 96, 8, 64, &global(16)),
        ),
        (
            "eight rows a page, one card",
            of(one_card(37), 8),
            routing(23, 37, 8, 128, &global(128)),
        ),
        (
            "one expert, two rows a page",
            of(two_cards(96), 2),
            one_expert,
        ),
    ]);
}

#[test]
fn degenerate_routings() {
    // Every on-card pick on expert 5 (the rest on the other card).
    let one_expert: Vec<u32> = (0..96)
        .flat_map(|_| [5, 64, 64, 64, 64, 64, 64, 64])
        .collect();
    // Experts 0..16 only, even ones: empty experts between and after.
    let even: Vec<u32> = (0..16).map(|x| 2 * x).collect();
    check(&[
        ("one expert", two_cards(96), one_expert),
        ("off the card", two_cards(40), vec![64; 40 * 8]),
        (
            "empty experts",
            two_cards(64),
            routing(
                4,
                64,
                8,
                64,
                &even.iter().copied().chain(64..72).collect::<Vec<_>>(),
            ),
        ),
        (
            "37 tokens",
            two_cards(37),
            routing(5, 37, 8, 64, &global(128)),
        ),
        (
            "one token",
            two_cards(1),
            routing(6, 1, 8, 64, &global(128)),
        ),
        (
            "one token, one card",
            one_card(1),
            routing(7, 1, 8, 128, &global(128)),
        ),
    ]);
}

/// A table captured once and replayed over other ids written in place is theirs: its job lists
/// depend on the shapes alone.
#[test]
fn a_captured_table_replays_with_the_ids_it_finds() {
    with_session(|s| {
        let shape = two_cards(48);
        let plan = s.route_plan(shape).unwrap();
        let first = routing(8, 48, 8, 64, &global(128));
        let ids = s.upload_bits(&first, 48, 8, Elem::I32).unwrap();
        s.begin_trace().unwrap();
        let pages = s.route_pages(&ids, &plan).unwrap();
        let id = s.end_trace().unwrap();
        assert_eq!(
            device_table(s, &pages),
            model(&first, shape, false, false),
            "the capture"
        );
        for seed in [9, 10] {
            let next = routing(seed, 48, 8, 64, &global(128));
            s.write_bits(&ids, &next).unwrap();
            s.replay(id).unwrap();
            assert_eq!(
                device_table(s, &pages),
                model(&next, shape, false, false),
                "replay over routing {seed}"
            );
        }
        s.release_trace(id).unwrap();
        s.free_route_pages(pages).unwrap();
        s.free(ids).unwrap();
        s.free_route_plan(plan).unwrap();
    });
}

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

/// The table composes with the gather and the grouped product: `x`'s rows by `page_rows` are each
/// page's tokens, and the grouped product of them by `page_ids` is the product of the model's
/// pages uploaded, bit for bit (an unused page names the zero block, which the product reads).
#[test]
fn it_composes_with_the_gather_and_the_grouped_product() {
    with_session(|s| {
        const H: usize = 64;
        const BLOCK: usize = 1;
        let shape = RouteShape {
            tokens: 24,
            k: 2,
            experts: 4,
            unused: Unused::ZeroBlock,
            page_tiles: 1,
        };
        let (t, e, p) = (shape.tokens, shape.experts, shape.pages());
        let ids = routing(11, t, 2, e, &global(8));
        let want = model(&ids, shape, false, false);
        let plan = s.route_plan(shape).unwrap();
        let dev_ids = s.upload_bits(&ids, t, 2, Elem::I32).unwrap();
        let pages = s.route_pages(&dev_ids, &plan).unwrap();
        let xv = values(12, t * H);
        let x = s.upload(&xv, t, H).unwrap();
        let a = s.select_rows(&x, &pages.page_rows).unwrap();
        let got_a = s.download(&a).unwrap();
        for slot in 0..32 * p {
            let row = want.page_rows[slot] as usize;
            assert_eq!(
                got_a[slot * H..][..H]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                xv[row * H..][..H]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "slot {slot}: token {row}'s row"
            );
        }
        // `gate`'s columns: `E` experts' blocks and the zero block.
        let cols = (e + 1) * BLOCK * 32;
        let mut wv = values(13, H * cols);
        for r in 0..H {
            wv[r * cols + e * BLOCK * 32..][..BLOCK * 32].fill(0.0);
        }
        let w = s.upload(&wv, H, cols).unwrap();
        let got = s
            .matmul_grouped(
                &a,
                &w,
                &pages.page_ids,
                BLOCK,
                Routed::Columns,
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap();
        let got = s.download(&got).unwrap();
        let host_rows: Vec<f32> = want
            .page_rows
            .iter()
            .flat_map(|&r| xv[r as usize * H..][..H].to_vec())
            .collect();
        let host_a = s.upload(&host_rows, 32 * p, H).unwrap();
        let host_ids = s.upload_bits(&want.page_ids, p, 1, Elem::I32).unwrap();
        let expect = s
            .matmul_grouped(
                &host_a,
                &w,
                &host_ids,
                BLOCK,
                Routed::Columns,
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap();
        let expect = s.download(&expect).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got),
            bits(&expect),
            "the grouped product of the pages"
        );
        // The unused pages read the zero block: their rows are zero.
        let used = want.page_ids.iter().filter(|&&id| id < e as u32).count();
        assert!(used < p);
        assert!(
            got[used * 32 * BLOCK * 32..].iter().all(|&v| v == 0.0),
            "unused pages are zero"
        );
    });
}

/// The ops and mover entries a captured table takes (run by hand: `--ignored --nocapture`).
#[test]
#[ignore = "measurement, run by hand"]
fn route_pages_cost() {
    with_session(|s| {
        for (t, e) in [
            (32, 64),
            (128, 64),
            (1024, 64),
            (32, 128),
            (128, 128),
            (1024, 128),
        ] {
            let shape = RouteShape {
                tokens: t,
                k: 8,
                experts: e,
                unused: Unused::ZeroBlock,
                page_tiles: 1,
            };
            let plan = s.route_plan(shape).unwrap();
            let ids = routing(t as u64, t, 8, e, &global(2 * e as u32));
            let dev = s.upload_bits(&ids, t, 8, Elem::I32).unwrap();
            s.sync().unwrap();
            let start = std::time::Instant::now();
            let fresh = s.route_pages(&dev, &plan).unwrap();
            s.sync().unwrap();
            let eager = start.elapsed();
            assert_eq!(device_table(s, &fresh), model(&ids, shape, false, false));
            s.free_route_pages(fresh).unwrap();
            s.begin_trace().unwrap();
            let pages = s.route_pages(&dev, &plan).unwrap();
            let id = s.end_trace().unwrap();
            // (what, units, entries, the busiest unit's entries) an op.
            let ops: Vec<(&str, usize, usize, usize)> = s
                .trace_ops(id)
                .unwrap()
                .iter()
                .map(|o| {
                    (
                        o.what,
                        o.entries.iter().filter(|r| !r.is_empty()).count(),
                        o.entries.iter().map(|r| r.len()).sum(),
                        o.entries.iter().map(|r| r.len()).max().unwrap_or(0),
                    )
                })
                .collect();
            let entries: usize = ops.iter().map(|o| o.2).sum();
            let busiest: usize = ops.iter().map(|o| o.3).sum();
            let start = std::time::Instant::now();
            s.replay(id).unwrap();
            s.sync().unwrap();
            let replay = start.elapsed();
            println!(
                "t {t:5} E {e:3}: {} ops, {entries} entries ({busiest} on the busiest unit an \
                 op, summed), eager {eager:?}, replay {replay:?} (ttsim)",
                ops.len()
            );
            for (what, units, n, _) in &ops {
                println!("    {what:24} units {units:3} entries {n}");
            }
            s.release_trace(id).unwrap();
            s.free_route_pages(pages).unwrap();
            s.free(dev).unwrap();
            s.free_route_plan(plan).unwrap();
        }
    });
}
