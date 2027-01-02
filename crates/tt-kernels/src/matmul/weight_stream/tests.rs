//! Host models of a streamed product's lists, interleaved at random.

use super::jobs::{freed, Streamed, SENT};
use crate::between_units::At;
use crate::job::Entry;
use crate::matmul::Fidelity;
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Step};
use tt_isa::dm::record::GatherFlags;
use tt_isa::dm::words::{Buffer, Credit, L1Multicast, L1Write, WaitCredit};
use tt_isa::dm::{credit_word, op, record};
use tt_isa::format::TileFormat;

use super::*;
use crate::tile_op::multicast::writer_list;
use std::collections::HashMap;
use std::ops::Range;
use tt_isa::dataflow::{Action, Stream};
use tt_isa::dm::CREDIT_WORDS;
use tt_isa::dram::Dram;

/// A product's jobs and its units' tiles.
type Built = (Vec<Job>, Vec<(u8, u8)>);

/// `[m, k, n]` tiles cut as `s` on a card's columns, ten rows: the jobs and their tiles.
fn product(tiles: [usize; 3], s: Shape, feed: Feed) -> Built {
    built(tiles, s, feed).unwrap()
}

fn built([m, k, n]: [usize; 3], s: Shape, feed: Feed) -> tensor::Result<Built> {
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc_elem(&mut alloc, m * 32, k * 32, Elem::F32).unwrap();
    let b = DramTensor::alloc_elem(&mut alloc, k * 32, n * 32, Elem::F32).unwrap();
    built_of(&mut alloc, [&a, &b], s, feed)
}

/// `B` of `[k, n]` tiles, block floating point.
fn packed_b(alloc: &mut DramAlloc, [k, n]: [usize; 2], stored: TileFormat) -> DramTensor {
    let bfp = crate::bfp::BfpFormat::of(stored).unwrap();
    let laid = alloc.alloc_laid([k, n], bfp.slot_bytes(), tensor::Layout::ByColumn);
    DramTensor::from_bfp(crate::bfp::BfpTensor::from_parts(
        k * 32,
        n * 32,
        bfp,
        laid.unwrap(),
    ))
}

fn built_of(
    alloc: &mut DramAlloc,
    [a, b]: [&DramTensor; 2],
    s: Shape,
    feed: Feed,
) -> tensor::Result<Built> {
    let columns = (1..=7).chain(10..=14);
    let tiles: Vec<(u8, u8)> = (2..12)
        .flat_map(|y| columns.clone().map(move |x| (x, y)))
        .collect();
    let product = Streamed {
        a,
        b,
        shape: s,
        feed,
        fidelity: Fidelity::HiFi2,
        out: Elem::F32.into(),
    };
    let work = product.work(alloc, &tiles, None)?;
    Ok((work.jobs, tiles))
}

/// One unit: RISCV B's entries, its chunks' kernels and RISCV NC's entries.
struct Unit {
    b: Vec<Entry>,
    kernels: Vec<Kernel>,
    nc: Vec<Entry>,
}

/// One chunk's kernel: `B`'s slot and what it must hold, the subblock whose partial it must find, and
/// whether it packs.
struct Kernel {
    b: (u32, Entry),
    loads: Option<usize>,
    packs: bool,
}

/// What a gather of `B` reads: its record but for the slot it lands in.
fn read_of(e: &[[u32; 8]]) -> (u32, [u32; 8]) {
    let g = record::Gather::of(&e[0]).unwrap();
    let first = record::TensorRef::decode([e[3], e[4]]).unwrap().first;
    (g.b_at, [g.word.bits(), g.j0, g.cols, first, 0, 0, 0, 0])
}

/// Each chunk's gather and writer's lists.
fn lists(job: &Job) -> Vec<(&Vec<Entry>, &Vec<Entry>)> {
    job.chunks(3)
        .map(|c| match c {
            [Step::List { entries: r, .. }, Step::Kernel { .. }, Step::List { entries: w, .. }] => {
                (r, w)
            }
            _ => panic!("a chunk is a gather, a kernel and a writer list"),
        })
        .collect()
}

/// The last gather of `B` in a list.
fn last_gather(e: &[[u32; 8]]) -> usize {
    (0..e.len())
        .rfind(|&i| {
            record::Gather::of(&e[i]).is_some_and(|g| g.word.contains(GatherFlags::A_RESIDENT))
        })
        .unwrap()
}

fn units(own: &[Job], streamed: &[Job]) -> Vec<Unit> {
    let cb = |s, a| crate::channel::Channel::local(0, s, 2).credit(a);
    let build = |(own, job): (&Job, &Job)| {
        let mut unit = Unit {
            b: Vec::new(),
            kernels: Vec::new(),
            nc: Vec::new(),
        };
        // A spare sender has no kernel: its batches, a read and a send each.
        if let [Step::Transfer { batches, .. }] = &job[..] {
            for batch in batches {
                unit.b.push(cb(Stream::Transfer, Action::Reserve));
                unit.b.extend(&batch.read);
                unit.b.push(cb(Stream::Transfer, Action::Push));
                unit.nc.push(cb(Stream::Transfer, Action::Wait));
                unit.nc.extend(&batch.write);
                unit.nc.push(cb(Stream::Transfer, Action::Pop));
            }
            return unit;
        }
        let (mut sections, mut subblock) = (Vec::new(), 0);
        for ((r0, w0), (r, w)) in lists(own).into_iter().zip(lists(job)) {
            unit.b.push(cb(Stream::Input, Action::Reserve));
            unit.b.extend(r);
            unit.b.push(cb(Stream::Input, Action::Push));
            let has = |l: &Vec<[u32; 8]>, op: u32| l.iter().any(|e| e[0] == op);
            let loads = r0
                .iter()
                .filter_map(WaitCredit::of)
                .any(|w| w.addr == SENT.address());
            let packs = has(w0, record::SCATTER) || has(w0, op::WRITE_L1);
            let b = read_of(&r0[last_gather(r0)..]);
            unit.kernels.push(Kernel {
                b,
                loads: loads.then_some(subblock),
                packs,
            });
            subblock += usize::from(packs);
            sections.push(w.clone());
        }
        unit.nc = writer_list(
            sections,
            cb(Stream::Output, Action::Wait),
            cb(Stream::Output, Action::Pop),
        );
        unit
    };
    own.iter().zip(streamed).map(build).collect()
}

/// Every unit's B, kernel and NC interleaved at random by `seed`: a kernel must find its chunk
/// in its slot, and the partial of its subblock, both as it starts and as it ends, and NC the
/// subblock it writes out in the packed slot. Nothing stalls; every credit word ends at zero.
fn run(units: &[Unit], tiles: &[(u8, u8)], seed: u64) -> std::result::Result<(), String> {
    const WORDS: usize = CREDIT_WORDS as usize;
    let at = |x: u32, y: u32| tiles.iter().position(|&t| t == (x as u8, y as u8)).unwrap();
    let word = |a: u32| (0..CREDIT_WORDS).position(|i| credit_word(i) == a);
    let n = units.len();
    let mut words = vec![[0u32; WORDS]; n];
    let mut slots: Vec<HashMap<u32, [u32; 8]>> = vec![HashMap::new(); n];
    let (mut out, mut partial) = (vec![0usize; n], vec![0usize; n]);
    let (mut packed, mut wrote) = (vec![0usize; n], vec![0usize; n]);
    let mut streams = vec![[[0u32; 2]; 3]; n];
    let stream = |s: Stream| match s {
        Stream::Input => 0,
        Stream::Output => 1,
        Stream::Transfer => 2,
    };
    // B's, the kernel's (two steps a chunk) and NC's next.
    let mut pc = vec![[0usize; 3]; n];
    let mut rng = seed;
    // How likely each unit is to run: some lag far behind the rest.
    let slow: Vec<u64> = (0..n as u64).map(|u| (u * 7919 + seed * 31) % 8).collect();
    loop {
        let mut runnable = Vec::new();
        for (u, unit) in units.iter().enumerate() {
            let ready = |e: &[u32; 8]| match e[0] {
                op::WAIT_CREDIT => {
                    let w = WaitCredit::of(e).unwrap();
                    words[u][word(w.addr).unwrap()].wrapping_sub(w.target) as i32 >= 0
                }
                op::CB => {
                    let cb = Buffer::of(e).unwrap();
                    let [rcv, cons] = streams[u][stream(cb.stream)];
                    (cb.action != Action::Reserve || rcv - cons < 2)
                        && (cb.action != Action::Wait || rcv > cons)
                }
                _ => true,
            };
            if unit.b.get(pc[u][0]).is_some_and(ready) {
                runnable.push((u, 0));
            }
            let [[ir, ic], [or, oc], _] = streams[u];
            if pc[u][1] < 2 * unit.kernels.len() && ir > ic && (pc[u][1] % 2 == 1 || or - oc < 2) {
                runnable.push((u, 1));
            }
            if unit.nc.get(pc[u][2]).is_some_and(ready) {
                runnable.push((u, 2));
            }
        }
        if runnable.is_empty() {
            break;
        }
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng >> 33
        };
        let (mut u, mut actor) = runnable[next() as usize % runnable.len()];
        for _ in 0..slow[u] {
            (u, actor) = runnable[next() as usize % runnable.len()];
        }
        if actor == 1 {
            let c = pc[u][1];
            let Kernel {
                b: (slot, want),
                loads,
                packs,
            } = units[u].kernels[c / 2];
            if slots[u].get(&slot) != Some(&want) {
                return Err(format!(
                    "unit {u}'s chunk {}: its slot holds another",
                    c / 2
                ));
            }
            if loads.is_some_and(|s| partial[u] != s + 1) {
                return Err(format!(
                    "unit {u}'s chunk {}: another subblock's partial",
                    c / 2
                ));
            }
            if c % 2 == 1 {
                if packs {
                    packed[u] += 1;
                    out[u] = packed[u];
                }
                streams[u][0][1] += 1;
                streams[u][1][0] += 1;
            }
            pc[u][1] += 1;
            continue;
        }
        let list = if actor == 0 {
            &units[u].b
        } else {
            &units[u].nc
        };
        let p = pc[u][actor];
        let e = list[p];
        pc[u][actor] += record::len(e[0]).max(1);
        match e[0] {
            op::CREDIT => {
                let c = Credit::of(&e).unwrap();
                let w = &mut words[at(c.x, c.y)][word(c.addr).unwrap()];
                *w = w.wrapping_add(c.value);
            }
            op::CB => {
                let cb = Buffer::of(&e).unwrap();
                match cb.action {
                    Action::Push => streams[u][stream(cb.stream)][0] += 1,
                    Action::Pop => streams[u][stream(cb.stream)][1] += 1,
                    _ => {}
                }
            }
            op::WRITE_L1_MCAST => {
                let m = L1Multicast::of(&e).unwrap();
                let ((x0, y0), (x1, y1)) = (m.corners.start, m.corners.end);
                if let Some(w) = word(m.tell) {
                    words[u][w] = words[u][w].wrapping_add(1);
                }
                for (y, x) in (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| (y, x))) {
                    let t = at(u32::from(x), u32::from(y));
                    // The NIU leaves the sender out.
                    if t == u {
                        continue;
                    }
                    if let Some(w) = word(m.tell) {
                        words[t][w] = words[u][w];
                    }
                    match word(m.to) {
                        Some(w) => words[t][w] = words[u][w],
                        None => {
                            let sent = slots[u][&m.from];
                            slots[t].insert(m.to, sent);
                        }
                    }
                }
            }
            op::WRITE_L1 | record::SCATTER => {
                // A partial of several requests is one write of the subblock.
                let first = p == 0 || list[p - 1][0] != op::WRITE_L1;
                wrote[u] += usize::from(first);
                if out[u] != wrote[u] {
                    return Err(format!(
                        "unit {u} writes subblock {} for {}",
                        out[u], wrote[u]
                    ));
                }
                if let Some(w) = L1Write::of(&e) {
                    partial[at(w.x, w.y)] = out[u];
                }
            }
            record::GATHER => {
                let g = record::Gather::of(&e).unwrap();
                if g.word.contains(GatherFlags::A_RESIDENT) {
                    let (slot, read) = read_of(&list[p..]);
                    slots[u].insert(slot, read);
                }
            }
            _ => {}
        }
    }
    for (u, unit) in units.iter().enumerate() {
        if pc[u] != [unit.b.len(), 2 * unit.kernels.len(), unit.nc.len()] {
            return Err(format!("unit {u} stalls at {:?}", pc[u]));
        }
        if words[u] != [0; WORDS] {
            return Err(format!("unit {u}'s words end at {:?}", words[u]));
        }
    }
    Ok(())
}

const CASES: [([usize; 3], Shape); 4] = [
    (
        [30, 9, 24],
        Shape {
            rows: 2,
            kq: 3,
            parts: 1,
            groups: 2,
            ring: 4,
        },
    ),
    (
        [30, 12, 32],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 2,
            ring: 3,
        },
    ),
    (
        [30, 24, 24],
        Shape {
            rows: 2,
            kq: 2,
            parts: 4,
            groups: 1,
            ring: 5,
        },
    ),
    (
        [10, 9, 34],
        Shape {
            rows: 1,
            kq: 3,
            parts: 1,
            groups: 3,
            ring: 3,
        },
    ),
];

/// `tiles` cut as `s` with a unit's own reads, and by each feed that seats its units alike, as [`run`] takes them.
fn fed(tiles: [usize; 3], s: Shape) -> Vec<(Feed, Vec<Unit>, Vec<At>)> {
    let (own, _) = product(tiles, s, Feed::Own);
    let sends = |job: &Job| matches!(job[..], [Step::Transfer { .. }]);
    let mut feeds = Vec::new();
    for feed in [Feed::Stream, Feed::Spare] {
        let (streamed, at) = product(tiles, s, feed);
        let mut pairs = own.iter().zip(&streamed);
        // Senders want a free tile beside a rectangle, which may take another order of seats.
        if pairs.all(|(own, job)| own.is_empty() == (job.is_empty() || sends(job))) {
            feeds.push((feed, units(&own, &streamed), at));
        }
    }
    feeds
}

/// The interleavings tried. A free counted one short shows in one of twenty.
const SEEDS: Range<u64> = 0..100;

/// Every chunk a unit's kernel takes, and every partial, is there under any interleaving of the
/// units, some far slower than others: what ttsim, whose requests complete in order, cannot show.
#[test]
fn a_stream_lands_what_each_unit_would_have_read_under_any_interleaving() {
    let mut spare = 0;
    for (tiles, s) in CASES {
        for (feed, units, at) in fed(tiles, s) {
            spare += usize::from(feed == Feed::Spare);
            for seed in SEEDS {
                run(&units, &at, seed)
                    .unwrap_or_else(|e| panic!("{tiles:?} {s:?} {feed:?} seed {seed}: {e}"));
            }
        }
    }
    assert!(spare >= 3, "{spare} cases with spare senders");
}

/// What [`choose`] cuts: Muse Glimmer 1.5's chunk products as they were timed fastest, or
/// within the model's error of it, and over a sweep of shapes nothing that a builder or
/// `session::linked_groups` then refuses.
#[test]
fn a_chosen_cut_builds_and_its_lists_are_cut() {
    let tiles: Vec<(u8, u8)> = (2..12)
        .flat_map(|y| (1..=7).chain(10..=14).map(move |x| (x, y)))
        .collect();
    let cut = |[m, k, n]: [usize; 3], stored: TileFormat, fidelity: Fidelity| {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, m * 32, k * 32, Elem::BF16).unwrap();
        let b = packed_b(&mut alloc, [k, n], stored);
        let s = choose(&a, &b, fidelity, tiles.len())?;
        let product = Streamed {
            a: &a,
            b: &b,
            shape: s,
            feed: Feed::Stream,
            fidelity,
            out: Elem::BF16.into(),
        };
        let work = product.work(&mut alloc, &tiles, None);
        let work = work.unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {s:?}: {e}"));
        crate::session::linked_groups(&work.jobs, tiles.len())
            .unwrap_or_else(|e| panic!("[{m}, {k}, {n}] {s:?}: {e}"));
        Some(s)
    };
    let shape = |kq, parts, groups| Shape {
        rows: 2,
        kq,
        parts,
        groups,
        ring: 3,
    };
    for (tiles, want) in [
        ([30, 208, 624], shape(26, 2, 4)),
        ([30, 312, 208], shape(26, 4, 2)),
        ([30, 208, 136], shape(26, 2, 4)),
        ([30, 64, 208], shape(32, 1, 8)),
    ] {
        let bfp8 = |fidelity| cut(tiles, TileFormat::BFP8, fidelity);
        assert_eq!(bfp8(Fidelity::HiFi2), Some(want), "{tiles:?}");
        assert_eq!(bfp8(Fidelity::HiFi4), None, "only what was measured");
        for stored in [TileFormat::BFP4, TileFormat::BFP2] {
            let s = cut(tiles, stored, Fidelity::HiFi2);
            println!("{tiles:?} {stored:?}: {s:?}");
            assert!(s.is_some(), "{tiles:?} {stored:?}");
        }
    }
    let two_strips = cut([4, 208, 624], TileFormat::BFP8, Fidelity::HiFi2);
    assert_eq!(two_strips, None);
    // In all of L1, and under a capture's persistent region.
    let data = tt_isa::l1::DATA;
    let stored = [TileFormat::BFP8, TileFormat::BFP4, TileFormat::BFP2];
    let ends = [(data.end, 20), (data.base + data.len() / 2, 0)];
    for (stored, (end, least)) in stored.into_iter().flat_map(|f| ends.map(|e| (f, e))) {
        let _arena = crate::plan_context::narrowed(end);
        let mut chosen = 0;
        for m in [16, 23, 30, 32, 64] {
            for k in [64, 80, 129, 208, 400] {
                for n in [31, 136, 208, 624] {
                    if let Some(s) = cut([m, k, n], stored, Fidelity::HiFi2) {
                        chosen += 1;
                        println!("[{m}, {k}, {n}] {stored:?} below {end:#x}: {s:?}");
                    }
                }
            }
        }
        println!("{chosen} of the sweep's {stored:?} shapes stream below {end:#x}");
        assert!(chosen > least, "{chosen}");
    }
}

/// All of `K` in one chunk and several subblocks: each chunk ends a subblock, so the packer, two
/// chunks ahead of NC, would write a result over one not yet sent. One subblock has no next.
#[test]
fn several_subblocks_of_one_chunk_each_are_refused() {
    for feed in [Feed::Own, Feed::Stream] {
        for (n, kq, builds) in [(24, 3, true), (24, 9, false), (2 * WIDTH, 9, true)] {
            let s = Shape { kq, ..CASES[0].1 };
            assert_eq!(built([30, 9, n], s, feed).is_ok(), builds, "{n} {kq}");
        }
    }
}

/// The negative control: a sender that waits for one free fewer than it has readers overwrites
/// a slot in use.
#[test]
fn a_sender_short_of_one_free_is_caught() {
    for (tiles, s) in CASES {
        for (feed, mut units, at) in fed(tiles, s) {
            for e in units.iter_mut().flat_map(|u| &mut u.nc) {
                WaitCredit::edit(e, |w| {
                    if w.addr >= freed(0).address() {
                        w.target = w.target.saturating_sub(1);
                    }
                });
            }
            assert!(
                SEEDS
                    .into_iter()
                    .any(|seed| run(&units, &at, seed).is_err()),
                "{tiles:?} {s:?} {feed:?}: no interleaving shows it"
            );
        }
    }
}

/// Each spare sender computes nothing and has its own rectangle, and what it sends passes no other unit.
#[test]
fn a_spare_senders_tree_meets_no_others() {
    let cut = Shape {
        rows: 2,
        kq: 32,
        parts: 3,
        groups: 1,
        ring: 3,
    };
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc_elem(&mut alloc, 64 * 32, 256 * 32, Elem::BF16).unwrap();
    let b = packed_b(&mut alloc, [256, 64], TileFormat::BFP8);
    let (jobs, tiles) = built_of(&mut alloc, [&a, &b], cut, Feed::Spare).unwrap();
    let sends = |job: &Job| matches!(job[..], [Step::Transfer { .. }]);
    let computes: Vec<At> = (jobs.iter().zip(&tiles))
        .filter(|(job, _)| !job.is_empty() && !sends(job))
        .map(|(_, &at)| at)
        .collect();
    assert_eq!(computes.len(), 96);
    let senders: Vec<At> = (jobs.iter().zip(&tiles))
        .filter(|(job, _)| sends(job))
        .map(|(_, &at)| at)
        .collect();
    let mut sent_to: Vec<At> = Vec::new();
    for (job, &(x, y)) in jobs.iter().zip(&tiles).filter(|(job, _)| sends(job)) {
        let [Step::Transfer { batches, .. }] = &job[..] else {
            unreachable!("filtered")
        };
        let to = L1Multicast::of(&batches[0].write[1]).unwrap().corners;
        let (last, between) = (to.end, |t: &At| {
            (t.0 == x && (to.end.1 + 1..y).contains(&t.1))
                || (t.1 == y && (to.end.0 + 1..x).contains(&t.0))
        });
        assert!(last.0 == x && last.1 < y || last.1 == y && last.0 < x);
        assert!(!tiles.iter().any(between), "({x}, {y}) sends past a unit");
        let held =
            |t: &&At| (to.start.0..=last.0).contains(&t.0) && (to.start.1..=last.1).contains(&t.1);
        assert!(!senders.iter().any(|t| held(&t)));
        sent_to.extend(computes.iter().filter(held));
    }
    sent_to.sort_unstable();
    let mut all = computes.clone();
    all.sort_unstable();
    assert_eq!(sent_to, all, "every unit has one sender");
    // A sender's batches are cut with its readers' chunks.
    let groups = crate::session::linked_groups(&jobs, tiles.len()).unwrap();
    let groups = groups.expect("the units wait on each other");
    let rounds = groups.iter().map(Vec::len).max().unwrap();
    for (job, groups) in jobs.iter().zip(&groups).filter(|(job, _)| !job.is_empty()) {
        assert_eq!(groups.len(), rounds);
        if let [Step::Transfer { batches, .. }] = &job[..] {
            let cut: usize = (groups.iter().flatten().flatten())
                .map(|step| match step {
                    Step::Transfer { batches, .. } => batches.len(),
                    _ => 0,
                })
                .sum();
            assert_eq!(cut, batches.len());
        }
    }
}
