//! Which places of a dense row are its `k` largest, `k` up to 2,047, as flags a mover slides
//! together ([`tt_isa::compact`]): one node of a choice over a row of any length.
//!
//! **A tree.** A row too long for `Dst` is cut into segments of [`SEGMENT`] places. Each is a job:
//! its `k` best, in the order they lie, as a short row of keys and one of ids. Those rows end to end
//! are a row again, [`fan_in`] times shorter, until one segment is left, whose ids are the result.
//! Nothing here depends on the row's length: a longer one is more jobs side by side, and a level
//! more each time it grows [`fan_in`]-fold.
//!
//! **The order** is argmax's and [`super::topk`]'s: any NaN above every number, `-0` equal to `+0`,
//! of equals the earliest. It is total, a segment's survivors stay in the order they lay, and a place
//! among the `k` best of the row is among the `k` best of its segment; so the tree chooses exactly
//! what one sort of the row would ([`reference`]).
//!
//! **One job** ([`math`]) is [`super::choose`]'s steps for scores of either sign:
//! 1. **Keys** (the first level's only): a score's bits, every NaN one key above infinity and `-0`
//!    `+0`. A place at or past the row's limit is [`NONE`], below every score.
//! 2. **The threshold:** the `k`-th largest key, a bit a round of its rank among all 32-bit keys.
//! 3. **Places** and 4. **the cut:** which of the threshold's equals are chosen, the earliest.
//! 5. **Flags:** 1 at a chosen place, else 0.
//!
//! The keys leave `Dst` after step 1, packed while step 2 only reads them.

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::compact::Compact;
use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

use super::choose::{self, At, Order, CUT_ROUNDS, LAST, NONE};
use super::{Cond, Format, LReg, LoopPolicy, Program};
use crate::code::Code;
use crate::datapath::{
    clear_unpacker0_adcs, config_program, pack_tile_from_dst, state_id, thread_config,
    tile_unpack_config, unpack_datums_to_dst, unpack_tile_to_dst,
};
use crate::l1::{PlanError, Requirements};
use crate::runtime::SemaphoreInit;

/// Places one job chooses among: what `Dst` holds beside the bisection's state.
pub const SEGMENT: usize = 1024 * choose::MAX_TILES;

/// The most a choice keeps: `iadd_imm`'s immediate.
pub const MAX_K: usize = 2047;

/// The datum of the limit's slot that holds the segment's first place: the first of the tile's last
/// row, which a fill of that row alone writes (`tt_isa::dm::op::FILL`).
const BASE_DATUM: u32 = 752;

/// Places a segment's survivors take in the next level's row: whole half tiles, so that each
/// segment writes its own.
pub const fn kept(k: usize) -> usize {
    k.next_multiple_of(512)
}

/// How many segments' survivors one job of the next level chooses among.
pub const fn fan_in(k: usize) -> usize {
    SEGMENT / kept(k)
}

/// One job's shape: jobs of the same shape are one program.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Node {
    /// The dense places it chooses among, 1 to [`SEGMENT`]; past the first level whole half tiles.
    pub places: usize,
    /// How many it keeps, 1 to [`MAX_K`].
    pub k: usize,
    /// The first level: its places are scores, of which those before the row's limit count.
    pub scores: bool,
    /// The last level: only the ids go on.
    pub last: bool,
}

/// The math role's program. `hand` hands the keys to the packer, `take` waits until it has them
/// (both empty at the last level, whose keys go nowhere).
fn math(node: Node, hand: Vec<Instruction>, take: Vec<Instruction>) -> Code {
    let Node { places, k, .. } = node;
    assert!((1..=SEGMENT).contains(&places), "{places} places");
    assert!((1..=MAX_K).contains(&k), "{k} kept");
    assert!(node.scores || places % 512 == 0, "whole half tiles");
    let at = At::of(choose::tiles(places));
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    if node.scores {
        // The limit and the segment's first place, each its row's first lane, into every lane.
        for row in [at.limit, at.limit + 4] {
            p.load(LReg::L4, Format::Int32, row);
            p.loadi_bits(LReg::L2, 0);
            p.if_(Cond::Eq0(LReg::LANE_X2), |p| p.mov(LReg::L4, LReg::L2));
            choose::fold(&mut p);
            p.store(LReg::L0, Format::Int32, row);
        }
        p.load(LReg::L1, Format::Int32, at.limit);
        p.isub_from(LReg::L1, LReg::L0);
        p.if_(Cond::Lt0(LReg::L0), |p| p.loadi_bits(LReg::L0, 0));
        p.store(LReg::L0, Format::Int32, at.limit);
    }
    p.loadi_bits(LReg::L0, k as u32);
    p.store(LReg::L0, Format::Int32, at.need);
    let mut out = Code::plain(p.finish());
    if node.scores {
        out = out.then(choose::keys(
            places,
            |p| {
                p.load(LReg::L5, Format::Int32, at.limit);
                p.loadi_bits(LReg::L4, 0x7f80_0000);
                p.loadi_bits(LReg::L3, LAST);
            },
            |p| {
                p.and(LReg::L0, LReg::L3, LReg::L2);
                p.if_(Cond::Eq0(LReg::L2), |p| p.mov(LReg::ZERO, LReg::L0));
                p.if_(Cond::Less(LReg::L4, LReg::L2), |p| {
                    p.mov(LReg::L3, LReg::L0)
                });
                p.if_(Cond::LessEq(LReg::L5, LReg::L1), |p| {
                    p.not(LReg::ZERO, LReg::L0)
                });
            },
        ));
    }
    // The rounds count whole groups of four rows: 128 places.
    let counted = places.next_multiple_of(128);
    let order = choose::keys(
        places,
        |p| {
            // All but `k` are left out.
            p.loadi_bits(LReg::L0, (counted as i32 - k as i32) as u32);
            p.store(LReg::L0, Format::Int32, at.need);
            p.load(LReg::L5, Format::Int32, at.value);
            choose::rank_key(p, LReg::L5, LReg::L3);
            p.loadi_bits(LReg::L4, NONE);
            p.loadi_bits(LReg::L3, LAST);
        },
        |p| {
            // Above the threshold first of all, at it by place, below it or no score last.
            p.mov(LReg::L3, LReg::L2);
            p.if_(Cond::LessEq(LReg::L5, LReg::L0), |p| {
                p.mov(LReg::L1, LReg::L2);
                p.if_(Cond::Less(LReg::L5, LReg::L0), |p| {
                    p.neg(LReg::L1, LReg::L2)
                });
            });
            p.if_(Cond::LessEq(LReg::L0, LReg::L4), |p| {
                p.mov(LReg::L3, LReg::L2)
            });
            p.mov(LReg::L2, LReg::L0);
        },
    );
    let mut flags = Program::new();
    flags.load(LReg::L5, Format::Int32, at.value);
    flags.iadd_imm(LReg::L5, -1, LReg::L5);
    flags.for_each_row_group(32 * places.div_ceil(512) as u32, |p, o| {
        p.load(LReg::L0, Format::Int32, o);
        // -1 at or past the cut, else 0.
        p.raw(encode::sfpgt(LReg::L5.index(), 0, 8).unwrap());
        p.iadd_imm(LReg::L0, 1, LReg::L0);
        p.store(LReg::L0, Format::Int32, o);
    });
    // The keys are the packer's from here to the end of the rounds, which only read them.
    out.then(Code::plain(hand))
        .then(choose::rounds(places, 32, Order::Ranks))
        .then(Code::plain(take))
        .then(order)
        .then(choose::rounds(places, CUT_ROUNDS, Order::Magnitudes))
        .then(flags.finish_code())
}

/// A job's slots and semaphores.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The dense row's tiles, scores or keys.
    pub in_at: u64,
    /// The row's limit at datum 0 and the segment's first place at [`BASE_DATUM`]; the first level's.
    pub limit_at: u64,
    /// The places' ids, past the first level.
    pub ids_at: u64,
    /// The keys, then the kept places' keys.
    pub keys_at: u64,
    /// The flags, then the kept places' ids.
    pub flags_at: u64,
    keyed: Semaphore,
    packed: Semaphore,
    unpacked: Semaphore,
    computed: Semaphore,
    pub init: Vec<SemaphoreInit>,
}

impl Layout {
    /// The fill that writes `first`, the segment's first place, where the kernel reads it.
    pub fn base_entry(&self, first: usize) -> [u32; 8] {
        use tt_isa::dm::{fill, op};
        // All but the tile's first 31 rows.
        let param = fill::param(31, 32);
        [
            op::FILL,
            first as u32,
            param,
            self.limit_at as u32,
            0,
            0,
            0,
            0,
        ]
    }

    /// The entry that slides the job's kept places together, places past the kept `fill`.
    pub fn compact_entry(&self, node: Node, first: usize, fill: u32) -> [u32; 8] {
        Compact {
            flags: self.flags_at as u32,
            keys: if node.last { 0 } else { self.keys_at as u32 },
            ids: if node.scores { 0 } else { self.ids_at as u32 },
            count: node.places as u32,
            first: first as u32,
            keep: kept(node.k) as u32,
            fill,
        }
        .encode()
    }
}

/// [`Layout`] for `node` in `arena`.
pub fn plan_layout_in(node: Node, arena: tt_isa::l1::Region) -> Result<Layout, PlanError> {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let n = choose::tiles(node.places) as u64 * TILE_SLOT;
    // The kept may take more places than there are.
    let out = n.max(kept(node.k).div_ceil(1024) as u64 * TILE_SLOT);
    let sizes = [
        ("choice row", n),
        ("choice limit", if node.scores { TILE_SLOT } else { 0 }),
        ("choice ids", if node.scores { 0 } else { n }),
        ("choice keys", if node.last { 0 } else { out }),
        ("choice flags", out),
    ];
    for (name, bytes) in sizes.into_iter().filter(|s| s.1 > 0) {
        req.scratch(name, bytes, align, 0..1);
    }
    let sems = [
        "choice unpacked",
        "choice computed",
        "choice keyed",
        "choice packed",
    ];
    let sems = &sems[..if node.last { 2 } else { 4 }];
    for &name in sems {
        req.semaphore(name, 0, 0..1);
    }
    let req = std::sync::Arc::new(req);
    let plan = req.plan(arena)?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let at = |i: usize| match sizes[i] {
        (_, 0) => 0,
        (name, _) => l1.addr(name),
    };
    let sem = |i: usize| l1.semaphore(sems[i % sems.len()]);
    Ok(Layout {
        in_at: at(0),
        limit_at: at(1),
        ids_at: at(2),
        keys_at: at(3),
        flags_at: at(4),
        unpacked: sem(0),
        computed: sem(1),
        keyed: sem(2),
        packed: sem(3),
        init: l1.semaphore_init(),
    })
}

/// The job's three roles: the row's tiles, and the first level's limit and first place, into `Dst`;
/// [`math`]; the keys, then the flags, out of the same rows.
pub fn roles(layout: &Layout, node: Node) -> crate::code::LoopedRoles {
    let n = choose::tiles(node.places);
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    for t in 0..n {
        unpack.extend(unpack_tile_to_dst(
            layout.in_at + t as u64 * TILE_SLOT,
            64 * t as u32,
        ));
    }
    if node.scores {
        let limit = At::of(n).limit;
        for (first, count, row) in [(0, 64, limit), (BASE_DATUM, 16, limit + 4)] {
            unpack.extend(unpack_datums_to_dst(layout.limit_at, first, count, row));
        }
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, layout.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let (hand, taken) = match node.last {
        true => (Vec::new(), Vec::new()),
        false => (
            sync::post_after(Unit::Sfpu, layout.keyed).to_vec(),
            sync::take(layout.packed, Before::SFPU).to_vec(),
        ),
    };
    let mut first = vec![state_id()];
    first.extend(sync::take(layout.unpacked, Before::SFPU));
    let mut math = Code::plain(first).then(math(node, hand, taken));
    math.ins
        .extend(sync::post_after(Unit::Sfpu, layout.computed));

    let mut pack = vec![state_id()];
    let tiles_to = |pack: &mut Vec<Instruction>, at: u64| {
        for t in 0..n {
            pack.extend(pack_tile_from_dst(
                at + t as u64 * TILE_SLOT + TILE_DATA,
                64 * t as u32,
            ));
        }
    };
    if !node.last {
        pack.extend(sync::take(layout.keyed, Before::PACKER));
        tiles_to(&mut pack, layout.keys_at);
        pack.extend(sync::post_after(Unit::Packer, layout.packed));
    }
    pack.extend(sync::take(layout.computed, Before::PACKER));
    tiles_to(&mut pack, layout.flags_at);
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    (
        [unpack, math.ins, pack],
        [Vec::new(), math.loops, Vec::new()],
    )
}

/// The places of `row`'s `k` largest among its first `limit`, ascending: one sort's, stable, in the
/// order this module's choice has.
pub fn reference(row: &[f32], limit: usize, k: usize) -> Vec<u32> {
    let mut at: Vec<u32> = (0..limit as u32).collect();
    at.sort_by(|&a, &b| {
        let (a, b) = (row[a as usize], row[b as usize]);
        match (a.is_nan(), b.is_nan()) {
            (false, false) => b.partial_cmp(&a).unwrap(),
            (a, b) => b.cmp(&a),
        }
    });
    at.truncate(k);
    at.sort_unstable();
    at
}

#[cfg(test)]
mod tests {
    use super::super::interp::Vector;
    use super::*;

    /// Row-major datums of a tile in the order `Dst` holds them (faces), or back.
    fn place(i: usize) -> usize {
        let (f, r, c) = (i / 256, i / 16 % 16, i % 16);
        (f / 2 * 16 + r) * 32 + f % 2 * 16 + c
    }

    /// One job's survivors, keys and ids: the program on the interpreter, then the compaction.
    fn job(
        node: Node,
        dense: &[u32],
        ids: Option<&[u32]>,
        (limit, first): (usize, usize),
        fill: u32,
    ) -> [Vec<u32>; 2] {
        let n = choose::tiles(node.places);
        // Padding holds what would win if it were counted.
        let mut dense = dense.to_vec();
        dense.resize(1024 * n, f32::NAN.to_bits());
        let mut v = Vector::new();
        for (t, d) in dense.chunks(1024).enumerate() {
            v.put_tile(64 * t, &(0..1024).map(|i| d[place(i)]).collect::<Vec<_>>());
        }
        let mut limits = vec![0x1234_5678; 1024];
        limits[0] = limit as u32;
        limits[64..80].fill(first as u32);
        v.put_tile(64 * n, &limits);
        let read = |v: &Vector| {
            let mut out = vec![0; 1024 * n];
            for t in 0..n {
                for (i, x) in v.tile(64 * t).into_iter().enumerate() {
                    out[1024 * t + place(i)] = x;
                }
            }
            out
        };
        // The keys as the packer has them: after the program's own first part.
        let keyed = {
            let mut v = v.clone();
            // Cut at an instruction the math program has none of.
            let mark = state_id();
            let marked = math(node, vec![mark], Vec::new()).expand();
            let end = marked.iter().position(|i| *i == mark).unwrap();
            v.run(&marked[..end]).unwrap();
            read(&v)
        };
        v.run(&math(node, Vec::new(), Vec::new()).expand()).unwrap();
        let flags = read(&v);
        assert!(flags[..node.places].iter().all(|&f| f <= 1));
        let kept = (0..node.places).filter(|&c| flags[c] == 1);
        let at = |c: usize| ids.map_or((first + c) as u32, |ids| ids[c]);
        let (mut k, mut i): (Vec<_>, Vec<_>) = kept.map(|c| (keyed[c], at(c))).unzip();
        assert!(k.len() <= node.k, "{} kept of {}", k.len(), node.k);
        k.resize(kept_(node), NONE);
        i.resize(kept_(node), fill);
        [k, i]
    }

    fn kept_(node: Node) -> usize {
        kept(node.k)
    }

    /// The whole tree over one row.
    fn tree(row: &[f32], limit: usize, k: usize) -> Vec<u32> {
        let bits: Vec<u32> = row.iter().map(|x| x.to_bits()).collect();
        let (mut keys, mut ids) = (bits, None::<Vec<u32>>);
        loop {
            let last = keys.len() <= SEGMENT;
            let (mut next_keys, mut next_ids) = (Vec::new(), Vec::new());
            for (s, seg) in keys.chunks(SEGMENT).enumerate() {
                let node = Node {
                    places: seg.len(),
                    k,
                    scores: ids.is_none(),
                    last,
                };
                let first = s * SEGMENT;
                let ids = ids.as_ref().map(|i| &i[first..first + seg.len()]);
                let fill = if last { u32::MAX } else { 0 };
                let [a, b] = job(node, seg, ids, (limit, first), fill);
                next_keys.extend(a);
                next_ids.extend(b);
            }
            if last {
                next_ids.retain(|&i| i != u32::MAX);
                return next_ids;
            }
            (keys, ids) = (next_keys, Some(next_ids));
        }
    }

    fn scores(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 40) as f32 / (1u64 << 22) as f32 - 2.0
            })
            .collect()
    }

    /// Rows that test the order and the ties, scores of both signs.
    fn cases(n: usize, k: usize) -> Vec<(&'static str, Vec<f32>)> {
        let mut extremes = scores(11, n);
        for (i, x) in [
            (0, f32::from_bits(1)),
            (1, -f32::from_bits(1)),
            (n / 5, f32::NEG_INFINITY),
            (n / 3, f32::INFINITY),
            (n / 2, f32::INFINITY),
            (n - 1, f32::MIN),
        ] {
            extremes[i] = x;
        }
        let mut nans = scores(13, n);
        for (i, bits) in [0x7fc0_0000, 0xffc0_0000, 0x7f80_0001, 0xffff_ffff]
            .into_iter()
            .enumerate()
        {
            nans[(i * 7 + 2) * n / 32] = f32::from_bits(bits);
        }
        vec![
            ("distinct", scores(n as u64, n)),
            (
                "few values, ties across the cut",
                scores(5, n).iter().map(|x| x.floor()).collect(),
            ),
            ("all equal, negative", vec![-1.5; n]),
            (
                "both zeros at the threshold",
                (0..n)
                    .map(|i| match i % 5 {
                        1 => -0.0,
                        2 if i < k => 2.0,
                        3 => -1.0,
                        _ => 0.0,
                    })
                    .collect(),
            ),
            ("infinities, subnormals, extremes", extremes),
            ("NaNs of every kind", nans),
            ("ascending", (0..n).map(|i| i as f32 - 9.0).collect()),
            ("all minus infinity", vec![f32::NEG_INFINITY; n]),
        ]
    }

    fn check(n: usize, k: usize, limits: &[usize]) {
        for (what, row) in cases(n, k) {
            for &limit in limits {
                assert_eq!(
                    tree(&row, limit, k),
                    reference(&row, limit, k),
                    "{n} places, {limit} count, {k} kept: {what}"
                );
            }
        }
    }

    #[test]
    fn one_segment_chooses_what_a_sort_does() {
        for (n, k) in [(2176, 512), (64, 5), (1024, 100), (130, 128)] {
            check(n, k, &[n, n - 1, k + 1, k, k - 1, 1, 0]);
        }
    }

    /// More kept than there are places.
    #[test]
    fn a_row_shorter_than_the_choice_is_chosen_whole() {
        check(96, 512, &[96, 17, 0]);
    }

    /// Two levels and a last segment of one part tile; limits at and either side of a segment.
    #[test]
    fn a_tree_chooses_what_one_sort_does() {
        check(
            2 * SEGMENT + 96,
            512,
            &[2 * SEGMENT + 96, SEGMENT + 1, SEGMENT, 700, 3],
        );
    }

    /// Three levels: at a fan-in of three, ten segments leave four rows, those two, those one.
    #[test]
    fn a_deeper_tree_chooses_what_one_sort_does() {
        let n = 9 * SEGMENT + 64;
        let row: Vec<f32> = scores(3, n).iter().map(|x| (x * 64.0).floor()).collect();
        for limit in [n, 5 * SEGMENT + 7] {
            assert_eq!(tree(&row, limit, 2047), reference(&row, limit, 2047));
        }
    }

    /// The comparison can fail: keeping one more differs wherever any is left out.
    #[test]
    fn a_choice_of_one_more_is_caught() {
        for (what, row) in cases(2176, 512) {
            assert_ne!(tree(&row, 2176, 513), reference(&row, 2176, 512), "{what}");
        }
    }

    #[test]
    fn the_programs_are_the_runner_s_and_their_lengths_are_known() {
        for (scores, last) in [(true, false), (false, false), (false, true), (true, true)] {
            let node = Node {
                places: SEGMENT,
                k: 512,
                scores,
                last,
            };
            let layout = plan_layout_in(node, crate::l1::arena()).unwrap();
            let ([_, ins, _], [_, loops, _]) = roles(&layout, node);
            let code = Code { ins, loops };
            code.fused().unwrap();
            println!(
                "{node:?}: {} words stored, {} pushed",
                code.stored().unwrap().0.len(),
                code.expand().len()
            );
        }
    }
}
