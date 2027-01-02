//! What a stream entry touches: byte ranges of GDDR and of L1, routers, or everything.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::{op, record, words};

use super::MESH_WORDS_LOCAL;

/// An address space a move touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Space {
    /// A GDDR channel.
    Gddr(u8),
    /// A unit's L1.
    L1(u16),
    /// NoC #1's routers, a byte each ([`tt_isa::noc::multicast::Tree::routers`]): a multicast
    /// writes those its tree passes, so two units' that share one are ordered, whatever they
    /// carry. In flight at once they can jam the NoC (`noc::multicast`, `PATH_RESERVE`). As a move
    /// is read, before its unit is known, the rectangle ([`words::Corners`]) in place
    /// of the routers ([`route_multicasts`]).
    Routers,
}

/// One move's footprint.
#[derive(Clone, Copy, Debug)]
pub(super) enum Access {
    Range {
        space: Space,
        lo: u64,
        hi: u64,
        write: bool,
    },
    /// Anything: a dependency on every unit both ways.
    Unknown,
}

/// Entries that touch nothing another unit can see.
pub(super) fn local(head: u32) -> bool {
    matches!(
        head,
        op::PAIR
            | op::CB
            | op::SHARED
            | op::RELEASED
            | op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::FILL_HALFWORDS
            | op::CHECK_FLAGS
            | op::COMPACT
            | op::INDEX_PICK
            | op::FILL
            | op::KERNEL
            | op::WAIT
            | op::BARRIER
            | op::POKE
            | op::LAUNCH
            | op::KERNEL_WAIT
            | op::TILIZE
            | op::UNTILIZE
            | op::WAIT_CREDIT
    ) || head == record::POKE_RUN
}

/// Who signals and waits on one of the tile's fixed op-level credit words
/// (`tt_isa::dm::credit_word`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditWord {
    /// The session's units credit it and wait on it, within an op (operand reuse's and
    /// multicast's counts, `crate::tile_op::reuse`): one unit's L1 word like any other.
    Session,
    /// An agent outside the session's movers rings it or counts in it (the mesh's E1s,
    /// [`crate::mesh::BELL`] and [`crate::mesh::ARRIVED`]): what it orders, the streams do not
    /// show.
    Agent,
}

/// Credit word `i`'s owner. Every word below `tt_isa::dm::CREDIT_WORDS` must be named here: one
/// that is not fails to compile (the assertion below), so a new word is classed before it is used.
pub const fn credit_word_owner(i: u32) -> CreditWord {
    use crate::tile_op::reuse::{FREED, FREED_B, READY, READY_B};
    let n = i as usize;
    if n == READY.index()
        || n == FREED[0].index()
        || n == FREED[1].index()
        || n == READY_B.index()
        || n == FREED_B[0].index()
        || n == FREED_B[1].index()
    {
        CreditWord::Session
    } else if i == crate::mesh::BELL || i == crate::mesh::ARRIVED {
        CreditWord::Agent
    } else {
        panic!("a credit word no owner is named for")
    }
}

const _: () = {
    let mut i = 0;
    while i < tt_isa::dm::CREDIT_WORDS {
        credit_word_owner(i);
        i += 1;
    }
};

/// The owner of the fixed credit word at L1 address `at`, `None` for any other address (a
/// channel's word in an op's own L1, `l1::Kind::Credit`, which is the session's).
pub(super) fn credit_owner_at(at: u32) -> Option<CreditWord> {
    let at = u64::from(at);
    if !(tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END).contains(&at) {
        return None;
    }
    let i = ((at - tt_isa::dm::CREDITS) / 16) as u32;
    let owner = credit_word_owner(i);
    if owner == CreditWord::Agent && MESH_WORDS_LOCAL.on() {
        return Some(CreditWord::Session);
    }
    Some(owner)
}

/// Does `w` signal or wait for an outside agent ([`CreditWord::Agent`])?
pub(super) fn signals_agent(w: [u32; 8]) -> bool {
    let at = match words::Credit::of(&w) {
        Some(c) => Some(c.addr),
        None => words::WaitCredit::of(&w).map(|c| c.addr),
    };
    at.and_then(credit_owner_at) == Some(CreditWord::Agent)
}

/// The footprint of one plain (or expanded) move `w` by a unit, `units` the session's coordinates.
fn access(w: [u32; 8], units: &[(u8, u8)], out: &mut Vec<Access>) {
    // Bytes of the L1 of the tile at `(x, y)`.
    let of_l1 = |(x, y): (u32, u32), at: u32, len: u32, write: bool| {
        let is_it = |&(ux, uy): &(u8, u8)| (u32::from(ux), u32::from(uy)) == (x, y);
        (units.iter().position(is_it)).map_or(Access::Unknown, |u| Access::Range {
            space: Space::L1(u as u16),
            lo: u64::from(at),
            hi: u64::from(at) + u64::from(len),
            write,
        })
    };
    // The mesh's exchange (`crate::mesh`): a `CREDIT` of its bell lets the card's E1 read the
    // sent tensors, and a `WAIT_CREDIT` (or `CREDIT`) of its arrival word stands for the other
    // card's E1 having written the received ones -- GDDR moves no entry here names. Both order
    // against every unit, both ways: pruned, the bell rang before the other units had written
    // what it sends, and the op after read before the data had come (`silicon_tp_gather`, run
    // `1795981347`; `step291`'s `a_traced_chain_of_gathers_replays_with_a_card_behind`). Any
    // word an outside agent owns is classed so ([`credit_word_owner`]), not the mesh's alone.
    if signals_agent(w) {
        out.push(Access::Unknown);
        return;
    }
    if let Some(m) = words::Move::of(&w) {
        out.push(gddr(&m));
    } else if let Some(r) = words::L1Read::of(&w) {
        out.push(of_l1((r.x, r.y), r.from, r.len, false));
    } else if let Some(s) = words::L1Write::of(&w) {
        out.push(of_l1((s.x, s.y), s.to, s.len, true));
    } else if let Some(c) = words::Credit::of(&w) {
        // One word of the peer's L1.
        out.push(of_l1((c.x, c.y), c.addr, 4, true));
    } else if let Some(m) = words::L1Multicast::of(&w) {
        let c = u64::from(m.corners.bits());
        out.push(Access::Range {
            space: Space::Routers,
            lo: c,
            hi: c + 1,
            write: true,
        });
        let reached = units.iter().filter(|&&at| m.corners.contains(at));
        for &(x, y) in reached {
            out.push(of_l1((x.into(), y.into()), m.to, m.len, true));
            if m.tell != 0 {
                out.push(of_l1((x.into(), y.into()), m.tell, 16, true));
            }
        }
    } else if !local(w[0]) {
        out.push(Access::Unknown);
    }
}

/// The GDDR side of `m`.
fn gddr(m: &words::Move) -> Access {
    let lo = u64::from(m.offset);
    Access::Range {
        space: Space::Gddr(m.channel as u8),
        lo,
        hi: lo + u64::from(m.len),
        write: m.op.writes(),
    }
}

/// Unit tile `from`'s multicasts in `accs`, each a rectangle until now, as the routers it passes.
pub(super) fn route_multicasts(accs: &mut Vec<Access>, from: (u8, u8)) {
    use tt_isa::noc::{multicast::Tree, niu::Niu};
    let mut rects = BTreeSet::new();
    accs.retain(|a| match *a {
        Access::Range {
            space: Space::Routers,
            lo,
            ..
        } => {
            rects.insert(lo as u32);
            false
        }
        _ => true,
    });
    for c in rects {
        let words::Corners { start, end } = words::Corners::from_bits(c);
        let tree = Tree::new(from, start, end, Niu::Noc1);
        accs.extend(tree.routers().map(|r| Access::Range {
            space: Space::Routers,
            lo: u64::from(r),
            hi: u64::from(r) + 1,
            write: true,
        }));
    }
}

/// The footprint of the entries `entries` (a list, a stream range or a section).
pub(super) fn accesses(entries: &[[u32; 8]], units: &[(u8, u8)], out: &mut Vec<Access>) {
    accesses_placed(entries, units, Placed::Span, out);
}

/// How the moves of a record placed by an index ([`indexed`]) are taken.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Placed {
    /// One span a channel, which also covers what lies between the blocks and tensors it moves.
    Span,
    /// Each move of the indices sampled, on its own.
    Each,
    /// Not at all.
    Skipped,
}

/// [`accesses`], the records placed by an index as `placed` says.
fn accesses_placed(
    entries: &[[u32; 8]],
    units: &[(u8, u8)],
    placed: Placed,
    out: &mut Vec<Access>,
) {
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i];
        if head[0] == op::LOOP {
            let Ok(block) = tt_isa::dm::LoopBlock::decode(&entries[i..]) else {
                out.push(Access::Unknown);
                return;
            };
            let Ok(()) = block.each(|_, body| {
                accesses_placed(body, units, placed, out);
                Ok::<_, std::convert::Infallible>(())
            });
            i += block.span();
            continue;
        }
        let n = record::len(head[0]).max(1);
        if record::is_record(head[0]) {
            let Some(rec) = entries.get(i..i + n) else {
                out.push(Access::Unknown);
                return;
            };
            if crate::trace::placed_by_index(head[0]) {
                if placed != Placed::Skipped {
                    indexed(rec, placed, out);
                }
            } else if head[0] != record::POKE_RUN
                && record::expand(rec, |w| {
                    access(w, units, out);
                    Ok(())
                })
                .is_err()
            {
                out.push(Access::Unknown);
            }
        } else {
            access(head, units, out);
        }
        i += n;
    }
}

/// [`accesses_placed`] of one step of a job.
pub(super) fn step_accesses(
    step: &crate::tensor::Step,
    units: &[(u8, u8)],
    placed: Placed,
    out: &mut Vec<Access>,
) {
    use crate::tensor::Step;
    match step {
        Step::List { entries, .. } => accesses_placed(entries, units, placed, out),
        Step::Transfer { batches, .. } => {
            for entries in batches.iter().flat_map(|b| [&b.read, &b.write]) {
                accesses_placed(entries, units, placed, out);
            }
        }
        Step::Kernel { .. } => {}
    }
}

/// The tile rows at each end of a table that bound its channels' extents ([`indexed`]): at least
/// the longest period of the channels a tile row touches (8, a chip's channels).
const EDGE_TILE_ROWS: u32 = 16;

/// A record whose rows come from indices in L1: every row its index could name, as one range a
/// channel (from its lowest byte to its highest). A row's bytes lie between its tile row's first
/// and last rows', so those two a tile row are enough to find each channel's extent. A
/// `GATHER_INDEXED`'s blocks of `B` lie in order along each channel, so its first and last index's
/// reads bound every one's.
///
/// Of a table's tile rows only the first and last [`EDGE_TILE_ROWS`] are taken: a channel's
/// addresses grow with the tile row (these records read interleaved tables only, tile `t` at slot
/// `t / n` of channel `t % n`; one laid by column is refused, `MoverError::LAYOUT`), and which channels
/// a tile row touches repeats every `n / gcd(ct, n)` tile rows, at most 8; so each channel's first
/// touch is among the first tile rows and its last among the last. Every tile row was taken: a
/// chunk's row select from Qwen4's 248,320-row table expanded each record ~15,500 times, 17 s of
/// one capture's analysis (run `1796696684`).
pub(super) fn indexed(rec: &[[u32; 8]], placed: Placed, out: &mut Vec<Access>) {
    // The indices' bound, and those whose rows lie in one tile row (a dense table's holds fewer than 32).
    let (bound, a_row) = if let Some(s) = record::SelectRows::of(&rec[0]) {
        (s.bound, s.word.indices_a_tile_row())
    } else if let Some(s) = record::ScatterRows::of(&rec[0]) {
        (s.bound, s.word.indices_a_tile_row())
    } else {
        // A `GATHER_INDEXED` with skipped blocks reads blocks `0..skip` only, and nothing for any
        // index past them: sampled over those.
        let by = rec.get(5).map(record::IndexedBy::of);
        let bound = by.map_or(1, |by| match by.skip {
            0 => by.bound,
            skip => skip.min(by.bound),
        });
        (bound, 32)
    };
    let bound = bound.max(1);
    let mut extent: BTreeMap<u8, (u64, u64, bool)> = BTreeMap::new();
    let mut ok = true;

    let tile_rows = bound.div_ceil(a_row);
    let edge = EDGE_TILE_ROWS;
    let sampled = match rec[0][0] {
        record::GATHER_INDEXED => 0..tile_rows,
        _ if tile_rows <= 2 * edge => 0..tile_rows,
        _ => 0..2 * edge,
    };
    let tile_row = |i: u32| match i < edge || tile_rows <= 2 * edge {
        true => i,
        false => tile_rows - 2 * edge + i,
    };
    let rows = sampled
        .map(tile_row)
        .flat_map(|r| [a_row * r, (a_row * r + a_row - 1).min(bound - 1)]);
    for v in rows {
        let mut emit = |w: [u32; 8]| {
            if let Some(m) = words::Move::of(&w).filter(|m| m.op.plain()) {
                if placed == Placed::Each {
                    out.push(gddr(&m));
                }
                let lo = u64::from(m.offset);
                let (hi, write) = (lo + u64::from(m.len), m.op.writes());
                let e = extent.entry(m.channel as u8).or_insert((lo, hi, write));
                e.0 = e.0.min(lo);
                e.1 = e.1.max(hi);
            }
            Ok(())
        };
        let r = if matches!(rec[0][0], record::SELECT_ROWS | record::GATHER_INDEXED) {
            record::expand_reads(rec, |_| v, &mut emit)
        } else {
            record::expand_writes(rec, |_| v, &mut emit)
        };
        if r.is_err() {
            ok = false;
            break;
        }
    }
    if !ok || extent.is_empty() {
        out.push(Access::Unknown);
        return;
    }
    if placed == Placed::Each {
        return;
    }
    for (c, (lo, hi, write)) in extent {
        out.push(Access::Range {
            space: Space::Gddr(c),
            lo,
            hi,
            write,
        });
    }
}
