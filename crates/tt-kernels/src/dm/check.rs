//! What the host refuses before a list reaches a mover: an entry outside its arena, a write to a tile
//! that is not the session's, a packet that breaks its ownership rules.

use crate::config::{self, Containment};
use crate::job::records;
use tt_isa::dataflow::{Channel, Endpoint};
use tt_isa::dm::{self, op, record, words, Entry, Mover, MoverError, Transform};
use tt_isa::noc::NocId;

use super::error::{DmError, Result};
use super::{DataMover, WriteNoc};

/// A program-restore list's check ([`DataMover::enqueue_program_restore`]): on B, at most
/// `dm::LIST_MAX` entries, each a plain `READ` (no transform) whose whole L1 range lies in
/// `tt_isa::l1::PROGRAM_CACHE`, decoded against the chip's `usable` channels as the mover will.
pub fn check_program_restore(mover: Mover, usable: u32, reads: &[[u32; 8]]) -> Result<()> {
    if reads.is_empty() || reads.len() > dm::LIST_MAX as usize {
        return Err(DmError::Invalid(MoverError::LENGTH));
    }
    if mover != Mover::B {
        return Err(DmError::Invalid(MoverError::DIRECTION));
    }
    for e in reads {
        if words::MoveOp::of(e[0]) != Some(words::MoveOp::Read) {
            return Err(DmError::Invalid(MoverError::OP));
        }
        match Entry::decode(usable, *e).map_err(DmError::Invalid)? {
            Entry::Move {
                descriptor,
                transform: Transform::None,
            } if tt_isa::l1::PROGRAM_CACHE
                .contains(u64::from(descriptor.l1), descriptor.range.len()) => {}
            _ => return Err(DmError::Invalid(MoverError::RANGE)),
        }
    }
    Ok(())
}

/// `op`'s access of `len` bytes at L1 address `l1` lies in `arena`: the data arena, or the trace
/// arena while a capture plans into it ([`DataMover::set_arena`]).
fn contained(
    arena: tt_isa::l1::Region,
    op: u32,
    l1: u32,
    len: u64,
) -> std::result::Result<(), MoverError> {
    let mode = config::process().containment;
    if mode == Containment::Off || arena.contains(u64::from(l1), len) {
        return Ok(());
    }
    if mode == Containment::Report {
        eprintln!("CONTAIN op={op:#x} l1={l1:#x} len={len}");
        return Ok(());
    }
    Err(MoverError::RANGE)
}

/// [`Entry::decode`], and a read or write's L1 range must be in `arena` ([`contained`]).
fn decode_contained(
    arena: tt_isa::l1::Region,
    usable: u32,
    e: [u32; 8],
) -> std::result::Result<Entry, MoverError> {
    let entry = Entry::decode(usable, e)?;
    match entry {
        Entry::Move { descriptor, .. } => {
            contained(arena, descriptor.op, descriptor.l1, descriptor.range.len())?;
        }
        Entry::CopyWords {
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps,
            src_rep,
            dst_rep,
            halfwords,
        } => {
            let width = if halfwords { 2u64 } else { 4u64 };
            for (at, stride, step) in [(src, src_stride, src_rep), (dst, dst_stride, dst_rep)] {
                let end = u64::from(at)
                    + u64::from(reps - 1) * u64::from(step)
                    + u64::from(count - 1) * u64::from(stride)
                    + width;
                if u64::from(at) < arena.base || end > arena.end {
                    return Err(MoverError::RANGE);
                }
            }
        }
        _ => {}
    }
    Ok(entry)
}

/// Expand the record `rec`, each entry it makes checked by `check`.
fn expand_checked(
    rec: &[[u32; 8]],
    check: impl Fn([u32; 8]) -> std::result::Result<(), MoverError>,
) -> Result<()> {
    record::expand(rec, check).map_err(DmError::Invalid)
}

impl<N: NocId> DataMover<N> {
    /// Check `entries` as the mover will, so a bad entry costs no PCIe: a
    /// plain entry decoded, a record expanded and every entry it makes decoded.
    pub(super) fn check(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check_as(self.mover, entries)
    }

    /// [`DataMover::check`] for `mover`'s direction: a packet's writer
    /// section is NC's, whichever mover it is queued on.
    fn check_as(&self, mover: Mover, entries: &[[u32; 8]]) -> Result<()> {
        if entries.is_empty() || entries.len() > dm::LIST_MAX as usize {
            return Err(DmError::Invalid(MoverError::LENGTH));
        }
        let usable = u32::from(self.usable);
        if let Some(pair) = words::Pair::of(&entries[0]) {
            if self.mover != Mover::B
                || tt_isa::dataflow::packet_length(entries[0]).map_err(DmError::Invalid)?
                    != entries.len()
            {
                return Err(DmError::Invalid(MoverError::LENGTH));
            }
            let writer = 1 + pair.reader as usize;
            let writer_end = writer + pair.writer as usize;
            self.check_as(Mover::B, &entries[1..writer])?;
            self.check_as(Mover::NC, &entries[writer..writer_end])?;
            check_pair(&entries[..writer_end]).map_err(DmError::Invalid)?;
            if pair.barriers != 0 {
                if entries[writer_end][0] != op::BARRIER {
                    return Err(DmError::Invalid(MoverError::OP));
                }
                self.check_as(Mover::B, &entries[writer_end..])?;
            }
            return Ok(());
        }
        let mut i = 0;
        while i < entries.len() {
            if entries[i][0] == op::LOOP {
                if mover != Mover::B {
                    return Err(DmError::Invalid(MoverError::DIRECTION));
                }
                let check_one = |e| self.check_entry(mover, usable, e);
                let block = dm::LoopBlock::decode(&entries[i..]).map_err(DmError::Invalid)?;
                block.each(|_, body| {
                    for rec in records(body) {
                        match rec {
                            [entry] => check_one(*entry).map_err(DmError::Invalid)?,
                            _ => expand_checked(rec, check_one)?,
                        }
                    }
                    Ok::<_, DmError>(())
                })?;
                i += block.span();
                continue;
            }
            let n = record::len(entries[i][0]);
            if !mover.permits(entries[i][0]) {
                return Err(DmError::Invalid(MoverError::DIRECTION));
            }
            if n == 1 {
                self.check_entry(mover, usable, entries[i])
                    .map_err(DmError::Invalid)?;
            } else {
                let rec = entries
                    .get(i..i + n)
                    .ok_or(DmError::Invalid(MoverError::LENGTH))?;
                expand_checked(rec, |e| decode_contained(self.arena, usable, e).map(drop))?;
            }
            i += n;
        }
        Ok(())
    }

    /// The plain entry `e` as `mover` will take it: decoded, its L1 in the arena, and another tile's L1
    /// or a credit word only where the session's lists may name it.
    fn check_entry(
        &self,
        mover: Mover,
        usable: u32,
        e: [u32; 8],
    ) -> std::result::Result<(), MoverError> {
        let entry = decode_contained(self.arena, usable, e)?;
        match entry {
            Entry::L1Write { x, y, .. } | Entry::Credit { x, y, .. }
                if tt_isa::noc::grid::is_ethernet_translated(x, y) =>
            {
                if mover != Mover::NC || self.write_noc.get() != WriteNoc::Noc1 {
                    return Err(MoverError::DIRECTION);
                }
                if !self.eth_writes.tiles.contains(&(x, y)) {
                    return Err(MoverError::RANGE);
                }
            }
            Entry::L1Write { .. }
            | Entry::L1Multicast { .. }
            | Entry::L1Read { .. }
            | Entry::Credit { .. }
                if !self.l1_writes.admits(&entry) =>
            {
                return Err(MoverError::RANGE);
            }
            // This tile's, in what its lists may name, or one of its op-level credit words
            // (`tt_isa::dm::CREDITS`), which no arena holds.
            Entry::WaitCredit { addr, .. } if !within(&CREDIT_WORDS, addr, 4) => {
                contained(self.arena, op::WAIT_CREDIT, addr, 4)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Check `entries` as [`DataMover::enqueue`] will before it writes them:
    /// the same decode, so a caller that times the check apart from the queue
    /// ([`DataMover::enqueue_checked`]) refuses exactly what `enqueue` would.
    pub fn check_list(&self, entries: &[[u32; 8]]) -> Result<()> {
        self.check(entries)
    }

    /// [`DataMover::enqueue_program_restore`]'s check ([`check_program_restore`]).
    pub fn check_program_restore(&self, reads: &[[u32; 8]]) -> Result<()> {
        check_program_restore(self.mover, u32::from(self.usable), reads)
    }
}

/// The Ethernet tiles a mover may write and credit ([`DataMover::set_eth_writes`]): each by
/// its translated coordinate (`tt_isa::eth::EthTile::translated`), which only an enabled tile
/// of this chip's ARC set has, and only those whose E1 runs a ring. What in them is the card's
/// decode (the ring's TX slots and doorbell).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EthWrites {
    pub tiles: Vec<(u8, u8)>,
}

impl EthWrites {
    /// The translated coordinates of `tiles`; `None` if one has none (ttsim's E12 and E13).
    pub fn of(tiles: &[tt_isa::eth::EthTile]) -> Option<Self> {
        let tiles = tiles
            .iter()
            .map(|t| t.translated())
            .collect::<Option<Vec<_>>>()?;
        Some(EthWrites { tiles })
    }
}

/// Where a mover's [`op::WRITE_L1`] entries may write: into `window` of the L1 of one of `tiles`.
/// The card checks only that a destination could be a Tensix tile and lies in `DATA`; a coordinate
/// of a tile this chip does not have is a NoC access nothing answers, which hangs the NoC and can
/// take the host down (`docs/learnings/ttsim-divergence.md` row 35). So the host refuses every
/// `WRITE_L1` but those into the tiles its session runs on (each read off the chip's grid) and the
/// window it keeps for them (a capture's persistent region, `docs/guide/l1-residency.md`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct L1Writes {
    /// `(x, y)` as the session names its tiles.
    pub tiles: Vec<(u8, u8)>,
    /// Inside `tt_isa::l1::DATA`; empty refuses every write.
    pub window: std::ops::Range<u64>,
    /// Where an [`op::READ_L1`] may also read, beyond `window`: a holder's slots, which its
    /// readers copy (`crate::tile_op::reuse`), wherever the op's arena placed them. Inside
    /// `tt_isa::l1::LISTED`; empty admits reads only inside `window`. Reading moves nothing into
    /// the tile read, so a capture's narrower write window (planned residency) leaves it.
    pub reads: std::ops::Range<u64>,
}

impl L1Writes {
    /// Whether [`op::WRITE_L1`] or [`op::WRITE_L1_MCAST`] entry `e` writes inside the window of
    /// the tiles (one of them, or a rectangle all of whose tiles are), [`op::READ_L1`] entry
    /// `e` reads inside the window or the read window of one of them, or [`op::CREDIT`] entry
    /// `e` credits a word inside the window of one of them or of its [`tt_isa::dm::CREDITS`] (as
    /// a 16-byte [`op::WRITE_L1_MCAST`] may set one of those).
    pub fn admits(&self, e: &Entry) -> bool {
        let ours = |x: u8, y: u8| self.tiles.contains(&(x, y));
        let window = |at, len| within(&self.window, at, len);
        // The op-level credit words are no op's L1 (`tt_isa::dm::CREDITS`): a credit to one of a
        // session tile's is admitted whatever the window, as is a multicast of one word's 16
        // bytes into them (a sender's ready count, `crate::tile_op::multicast`).
        match *e {
            Entry::L1Write { x, y, to, len, .. } => ours(x, y) && window(to, len),
            Entry::L1Read {
                x, y, from, len, ..
            } => ours(x, y) && (within(&self.reads, from, len) || window(from, len)),
            Entry::Credit { x, y, addr, .. } => {
                ours(x, y) && (within(&CREDIT_WORDS, addr, 4) || window(addr, 4))
            }
            Entry::L1Multicast {
                start: (x0, y0),
                end: (x1, y1),
                to,
                len,
                tell,
                ..
            } => {
                let told = tell.is_none_or(|word| within(&CREDIT_WORDS, word.get(), 16));
                let credit = len == 16 && to % 16 == 0 && within(&CREDIT_WORDS, to, len);
                let whole = x0 <= x1 && y0 <= y1;
                whole
                    && told
                    && (y0..=y1).all(|y| (x0..=x1).all(|x| ours(x, y)))
                    && (credit || window(to, len))
            }
            _ => false,
        }
    }
}

/// The tile's op-level credit words.
const CREDIT_WORDS: std::ops::Range<u64> = dm::CREDITS..dm::CREDITS_END;

/// Whether the `len` bytes at L1 address `at` lie in `range`.
fn within(range: &std::ops::Range<u64>, at: u32, len: u32) -> bool {
    let at = u64::from(at);
    at >= range.start && at + u64::from(len) <= range.end
}

/// A shared packet's ownership rules, beyond what each entry's decode checks:
/// every credit names the header's capacity (the role scripts carry it too,
/// from the same header), and the writer section only writes -- to GDDR, or
/// to other tiles' L1 ([`op::WRITE_L1`], checked against the mover's
/// [`L1Writes`]) -- so NC stays on NoC #1: an NC read would share B's NoC #0
/// initiator. `entries` is the header, the reader section and the writer
/// section.
pub fn check_pair(entries: &[[u32; 8]]) -> std::result::Result<(), MoverError> {
    let header = entries.first().ok_or(MoverError::LENGTH)?;
    let header = words::Pair::of(header).ok_or(MoverError::OP)?;
    let (capacity, readers) = (header.capacity, header.reader as usize);
    if entries.len() != 1 + readers + header.writer as usize {
        return Err(MoverError::LENGTH);
    }
    let endpoint = |writer: bool| {
        if writer {
            Endpoint::Writer
        } else {
            Endpoint::Reader
        }
    };
    // One pass over entry heads: the sections were each checked entry by
    // entry already (`DataMover::check`), so a record is judged by its kind.
    let each = |section: &[[u32; 8]], writer: bool| -> std::result::Result<(), MoverError> {
        let mut index = 0;
        while index < section.len() {
            let head = section[index];
            if head[0] == op::LOOP {
                if writer {
                    return Err(MoverError::DIRECTION);
                }
                index += dm::loop_span(head).ok_or(MoverError::LENGTH)?;
                continue;
            }
            let count = record::len(head[0]);
            if count > 1 {
                // Only the L1 -> GDDR records may be the writer's.
                if writer && record::direction(head[0]) != Some(record::Direction::Write) {
                    return Err(MoverError::OP);
                }
            } else {
                match Entry::decode(u32::MAX, head)? {
                    // The reader holds the producer's credits (input,
                    // transfer) and the writer the consumer's (output,
                    // transfer), every one at the header's capacity.
                    Entry::Buffer {
                        stream,
                        action,
                        capacity: c,
                    } if u32::from(c) == capacity
                        && Channel::of(stream, c)
                            .is_some_and(|ch| ch.permits(endpoint(writer), action)) => {}
                    Entry::Buffer { .. } => return Err(MoverError::OP),
                    Entry::Move { descriptor, .. } if writer && descriptor.op == op::WRITE => {}
                    Entry::L1Write { .. } | Entry::L1Multicast { .. } if writer => {}
                    // A cross-core channel's credits, either way (`crate::channel`).
                    Entry::Credit { .. } | Entry::WaitCredit { .. } if writer => {}
                    Entry::CheckFlags { .. } | Entry::Compact(_) if writer => {}
                    _ if writer => return Err(MoverError::OP),
                    _ => {}
                }
            }
            index += count;
        }
        Ok(())
    };
    each(&entries[1..1 + readers], false)?;
    each(&entries[1 + readers..], true)
}

#[cfg(test)]
mod l1_writes {
    use super::L1Writes;
    use tt_isa::dm::{words, Entry};

    /// A read window admits reads only: a holder's slots may be copied from, never written,
    /// and a read outside both windows, or of a tile not the session's, is refused.
    #[test]
    fn the_read_window_admits_reads_and_no_writes() {
        let admits = |w: &L1Writes, e| w.admits(&Entry::decode(0, e).unwrap());
        let w = L1Writes {
            tiles: vec![(1, 2)],
            window: 0x9_0000..0xA_0000,
            reads: 0x2_0000..0x8_0000,
        };
        let read = |x, from, len| {
            words::L1Read {
                x,
                y: 2,
                from,
                to: 0x3_0000,
                len,
            }
            .encode()
        };
        let write = |to, len| {
            words::L1Write {
                x: 1,
                y: 2,
                to,
                from: 0x3_0000,
                len,
            }
            .encode()
        };
        assert!(
            admits(&w, read(1, 0x2_0000, 0x1000)),
            "a read in the read window"
        );
        assert!(
            admits(&w, read(1, 0x9_0000, 0x1000)),
            "a read in the write window"
        );
        assert!(
            !admits(&w, read(1, 0x7_F000, 0x2000)),
            "a read past the read window"
        );
        assert!(
            !admits(&w, read(1, 0x8_0000, 0x1000)),
            "a read between the windows"
        );
        assert!(
            !admits(&w, read(3, 0x2_0000, 0x1000)),
            "a read of a tile not ours"
        );
        assert!(
            !admits(&w, write(0x2_0000, 0x1000)),
            "a write in the read window"
        );
        assert!(
            admits(&w, write(0x9_0000, 0x1000)),
            "a write in the write window"
        );
        let none = L1Writes { reads: 0..0, ..w };
        assert!(!admits(&none, read(1, 0x2_0000, 0x1000)), "no read window");
    }
}

#[cfg(test)]
mod program_restore {
    use super::{check_program_restore, DmError};
    use tt_isa::dm::{self, op, words, Mover};
    use tt_isa::l1::{DATA, PROGRAM_CACHE};

    const USABLE: u32 = 0xff;

    fn read(l1: u64, len: u32) -> [u32; 8] {
        // GDDR offset with the L1 address's 64-byte residue, as the session stores it.
        words::Move {
            op: words::MoveOp::Read,
            channel: 0,
            port: 0,
            offset: 0x10_0000 + (l1 % 64) as u32,
            l1: l1 as u32,
            len,
        }
        .encode()
    }

    fn code(r: Result<(), DmError>) -> u32 {
        match r {
            Ok(()) => dm::error::NONE,
            Err(DmError::Invalid(e)) => e.word(),
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn a_read_into_the_program_cache_passes() {
        let at = PROGRAM_CACHE.base + 0x40;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(at, 4096)])),
            0
        );
        let last = PROGRAM_CACHE.end - 64;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[read(last, 64)])),
            0
        );
    }

    #[test]
    fn anything_else_is_refused() {
        let at = PROGRAM_CACHE.base + 0x40;
        // Out of the cache: the arena, a range that starts in it and runs below, and past L1.
        for e in [read(DATA.base, 4096), read(PROGRAM_CACHE.base - 64, 128)] {
            assert_eq!(
                code(check_program_restore(Mover::B, USABLE, &[e])),
                dm::MoverError::RANGE.word(),
                "{e:x?}"
            );
        }
        assert_ne!(
            code(check_program_restore(
                Mover::B,
                USABLE,
                &[read(PROGRAM_CACHE.end - 64, 128)]
            )),
            dm::error::NONE
        );
        // Not a plain read.
        let mut w = read(at, 64);
        w[0] = op::WRITE;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[w])),
            dm::MoverError::OP.word()
        );
        // On NC, which only writes.
        assert_eq!(
            code(check_program_restore(Mover::NC, USABLE, &[read(at, 64)])),
            dm::MoverError::DIRECTION.word()
        );
        // A misaligned GDDR offset, an empty list and one too long.
        let mut m = read(at, 64);
        m[3] += 16;
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[m])),
            dm::MoverError::ALIGNMENT.word()
        );
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &[])),
            dm::MoverError::LENGTH.word()
        );
        let long = vec![read(at, 64); dm::LIST_MAX as usize + 1];
        assert_eq!(
            code(check_program_restore(Mover::B, USABLE, &long)),
            dm::MoverError::LENGTH.word()
        );
    }
}
