//! A sender's list streamed through its descriptors' region, for a list the
//! region does not hold whole (`tt_isa::eth::mover::queue::fits`): a mesh trace
//! whose exchanges send more entries and pieces than one loaded list holds.
//!
//! **The ring.** The region holds `slots` entries from [`queue::LIST`] and a
//! piece area from [`queue::pieces_at`]`(slots)` to [`queue::DESCRIPTORS_END`]
//! ([`RingShape`]). Entry `j` of the stream (transfer `BASE + j + 1`) lies in
//! slot `j % slots`, which is where E1 reads it: transfer `n` is entry
//! `(n - 1 - BASE) % LEN` (`eth_e1`'s queue loop). An entry's pieces lie
//! together in the piece area, laid in issue order and freed in issue order;
//! an entry whose pieces would run past the area's end starts at its start.
//!
//! **The hazard rule.** An issued slot and its pieces may be rewritten while
//! the end runs; an unissued one never; [`queue::LIMIT`] advances only after a
//! readback fence. It holds because of how `eth_e1` sends (its queue loop and
//! `send_vectored`):
//!
//! * E1 reads transfer `n`'s entry ([`queue::ENTRY_BYTES`] at its slot) and,
//!   for a vectored entry, every one of its pieces (each NoC-read into the
//!   stage, the piece words copied after the data) inside `send`, and writes
//!   `ISSUED = n` only after `send` returns. So once the host reads `ISSUED >=
//!   n`, E1 never reads transfer `n`'s slot or pieces again, and they may be
//!   rewritten at once: no guard band.
//! * E1 sends transfer `n` only if `LIMIT == 0` or `LIMIT >= n` (signed modulo
//!   2^32). The host writes LIMIT only after the entries and pieces up to it
//!   are written and fenced (posted writes, then a read back of the last one),
//!   so E1 never reads an entry the host has not finished writing.
//! * LIMIT `0` is "no bound", so the host never writes it: where `BASE +
//!   written` is 0 modulo 2^32, the bound holds one back (`u32::MAX`) until
//!   the next advance moves past it, and a stream whose last transfer would be
//!   count 0 is refused before anything is written ([`Mover::stream_start`]),
//!   so its last bound is never 0 either. `BASE` cannot move instead: it is
//!   the count E1 has sent, which the doorbells count against.
//! * `LEN` and `PIECES_AT` (E1 reads both at every send) are written once, at
//!   the start, while the end is idle (a reload's rule, [`Mover::load_entries`]).
//!
//! Every entry is checked as [`Mover::load_entries`] checks it, before any of
//! the stream is written ([`Mover::encode`]).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use tt_device::{Device, Transport, Window};
use tt_isa::eth::mover::queue;

use super::{Dir, Doorbell, Encoded, LinkError, Mover, Result};

/// The ring a streamed list runs through: `slots` entries from
/// [`queue::LIST`], and room for `pieces` pieces from
/// [`queue::pieces_at`]`(slots)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RingShape {
    pub slots: u32,
    pub pieces: u32,
}

impl RingShape {
    /// `slots` slots and the rest of the region for pieces; `None` where
    /// `slots` is 0 or past the region.
    pub const fn with_slots(slots: u32) -> Option<RingShape> {
        if slots == 0 || slots > queue::MAX {
            return None;
        }
        let pieces = (queue::DESCRIPTORS_END - queue::pieces_at(slots)) / queue::PIECE_BYTES;
        Some(RingShape {
            slots,
            pieces: pieces as u32,
        })
    }

    /// The ring for `list`: the region split between entries and pieces as
    /// the list's own entries and pieces are, its piece area never smaller
    /// than the entry with the most pieces. `None` where an entry has more
    /// pieces than any ring of two slots holds.
    pub fn for_list(list: &[Encoded]) -> Option<RingShape> {
        let entries = list.len().max(1) as u64;
        let pieces: u64 = list.iter().map(|e| u64::from(e.pieces())).sum();
        let most = list.iter().map(Encoded::pieces).max().unwrap_or(0);
        let region = queue::DESCRIPTORS_END - queue::LIST;
        let even = region * entries / (entries * queue::ENTRY_BYTES + pieces * queue::PIECE_BYTES);
        let slots = even.clamp(2, u64::from(queue::MAX)) as u32;
        let ring = RingShape::with_slots(slots)?;
        if ring.pieces >= most {
            return Some(ring);
        }
        let room = region.checked_sub(u64::from(most) * queue::PIECE_BYTES)?;
        let slots = (room / queue::ENTRY_BYTES) as u32;
        (slots >= 2).then_some(())?;
        RingShape::with_slots(slots).filter(|r| r.pieces >= most)
    }
}

/// What a stream saw, for the meter: how near E1 came to its bound, and how
/// long it waited there.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// The stream's entries and its ring.
    pub entries: u32,
    pub ring: Option<RingShape>,
    /// The fewest entries written and not yet sent that a poll saw ahead of E1
    /// while some were still to write: 0 is E1 at its bound.
    pub min_ahead: u32,
    /// Host time E1 was seen at its bound with its doorbell past it: a send
    /// the bound held back, the refill late.
    pub stalled: Duration,
    /// Polls of `ISSUED`, and the polls that wrote entries.
    pub polls: u32,
    pub refills: u32,
}

/// A mutation of the stream's hazard rule, for the gates that show each is
/// caught. Never set outside them.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StreamFault {
    /// LIMIT one past what is written.
    LimitEarly,
    /// A slot rewritten while its last entry is one short of sent.
    SlotEarly,
    /// LIMIT never advanced past the first window.
    NoAdvance,
}

/// Writes to an end's L1, `(address, bytes)`, in order.
type Writes = Vec<(u64, Vec<u8>)>;

/// A list being streamed through an end's ring ([`Mover::stream_start`],
/// [`Mover::stream_refill`]).
pub struct QueueStream {
    dir: Dir,
    list: Vec<Encoded>,
    ring: RingShape,
    /// `ISSUED` when the stream started: entry `j` is transfer `base + j + 1`.
    base: u32,
    /// Entries written to the ring.
    written: u32,
    /// Entries E1 has sent, as last read.
    sent: u32,
    /// Written entries' pieces not yet freed, in issue order: `(entry,
    /// first piece, pieces)`.
    live: VecDeque<(u32, u32, u32)>,
    stats: StreamStats,
    at_bound: Option<Instant>,
    fault: Option<StreamFault>,
}

impl QueueStream {
    /// The direction it sends.
    pub fn dir(&self) -> Dir {
        self.dir
    }

    /// Its entries.
    pub fn len(&self) -> u32 {
        self.list.len() as u32
    }

    /// Never: a stream has at least one entry.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Entries written to the ring so far.
    pub fn written(&self) -> u32 {
        self.written
    }

    /// Entries E1 had sent at the last poll.
    pub fn sent(&self) -> u32 {
        self.sent
    }

    /// Every entry written: E1 sends the rest with no host.
    pub fn written_all(&self) -> bool {
        self.written == self.len()
    }

    /// `ISSUED` when the stream started.
    pub fn base(&self) -> u32 {
        self.base
    }

    /// What it saw ([`StreamStats`]).
    pub fn stats(&self) -> StreamStats {
        let mut s = self.stats;
        if let Some(t) = self.at_bound {
            s.stalled += t.elapsed();
        }
        s
    }

    /// Mutate the hazard rule from now on (gates only).
    #[doc(hidden)]
    pub fn set_fault(&mut self, fault: Option<StreamFault>) {
        self.fault = fault;
    }

    /// The bound for `written` entries: their last transfer, held one back
    /// where that is 0 modulo 2^32 (LIMIT 0 is no bound). A stream's last
    /// transfer is never count 0 ([`ends_at_zero`], refused at its start), so
    /// a bound held back is never its last.
    fn bound(&self) -> u32 {
        let mut n = self.base.wrapping_add(self.written);
        if self.fault == Some(StreamFault::LimitEarly) && !self.written_all() {
            n = n.wrapping_add(1);
        }
        if n == 0 {
            n = u32::MAX;
        }
        n
    }

    /// Room for `n` pieces, laid together after the newest live entry's, or
    /// from the area's start where they would run past its end; `None` until
    /// earlier entries are sent.
    fn place(&self, n: u32) -> Option<u32> {
        let room = self.ring.pieces;
        let (Some(&(_, tail, _)), Some(&(_, last, last_n))) = (self.live.front(), self.live.back())
        else {
            return (n <= room).then_some(0);
        };
        let head = last + last_n;
        if last >= tail {
            // Live pieces in `[tail, head)`: free after `head` and before `tail`.
            if head + n <= room {
                Some(head)
            } else {
                (n <= tail).then_some(0)
            }
        } else {
            // Wrapped: free in `[head, tail)`.
            (head + n <= tail).then_some(head)
        }
    }

    /// Lay as many unwritten entries as are free: `(slot writes, piece
    /// writes)`, each `(address, bytes)`.
    fn lay(&mut self) -> (Writes, Writes) {
        let early = u32::from(self.fault == Some(StreamFault::SlotEarly));
        let (mut slots, mut pieces): (Writes, Writes) = (vec![], vec![]);
        while self.written < self.len() {
            let j = self.written;
            // Slot `j % slots` last held entry `j - slots`, free once it is sent.
            if j >= self.sent + self.ring.slots + early {
                break;
            }
            let e = &self.list[j as usize];
            let n = e.pieces();
            let first = if n == 0 {
                0
            } else {
                match self.place(n) {
                    Some(f) => f,
                    None => break,
                }
            };
            let at = queue::LIST + u64::from(j % self.ring.slots) * queue::ENTRY_BYTES;
            let bytes = e.entry_bytes(first);
            match slots.last_mut() {
                Some((a, b)) if *a + b.len() as u64 == at => b.extend_from_slice(&bytes),
                _ => slots.push((at, bytes.to_vec())),
            }
            if n > 0 {
                let at = queue::pieces_at(self.ring.slots) + u64::from(first) * queue::PIECE_BYTES;
                let bytes = e.piece_bytes();
                match pieces.last_mut() {
                    Some((a, b)) if *a + b.len() as u64 == at => b.extend_from_slice(&bytes),
                    _ => pieces.push((at, bytes)),
                }
                self.live.push_back((j, first, n));
            }
            self.written += 1;
        }
        (slots, pieces)
    }
}

/// Does a stream of `len` transfers after `issued` end at count 0 modulo 2^32,
/// where its last bound would be LIMIT 0, no bound? Such a stream is refused.
pub(crate) fn ends_at_zero(issued: u32, len: usize) -> bool {
    issued.wrapping_add(len as u32) == 0
}

impl Mover {
    /// Start streaming `list` (checked, [`Mover::encode`]) from the sending
    /// end of `dir` through `ring`: as [`Mover::load_entries`] (the end idle,
    /// a reload's rule), with the ring's first entries written and LIMIT at
    /// the last of them. Then [`Mover::stream_refill`] until
    /// [`QueueStream::written_all`]. The hazard rule is the module's.
    pub fn stream_start<T: Transport>(
        &mut self,
        d: &mut Device<T>,
        w: &Window,
        dir: Dir,
        doorbell: Doorbell,
        list: Vec<Encoded>,
        ring: RingShape,
    ) -> Result<QueueStream> {
        let (_, i) = self.end(dir);
        if self.seq[i] != 0 {
            return Err(LinkError::Invalid(
                "a queue never follows a host-posted send in its direction",
            ));
        }
        if list.is_empty() || list.len() > i32::MAX as usize {
            return Err(LinkError::Invalid("a stream holds 1..2^31 transfers"));
        }
        if RingShape::with_slots(ring.slots).is_none_or(|r| r.pieces < ring.pieces) {
            return Err(LinkError::Invalid(
                "a stream's ring is past its descriptors (queue::fits)",
            ));
        }
        if list.iter().any(|e| e.pieces() > ring.pieces) {
            return Err(LinkError::Invalid(
                "a streamed entry has more pieces than its ring holds",
            ));
        }
        // LIMIT is never 0 (no bound): a stream whose last transfer would be
        // count 0 is refused here, before anything is written. The end is idle
        // (a reload's rule, checked again as the queue is configured), so
        // `ISSUED` is where the list will start.
        let issued = d.read32(w, self.end(dir).0.coord(), queue::ISSUED)?;
        if ends_at_zero(issued, list.len()) {
            return Err(LinkError::Invalid(
                "a stream whose last transfer would be count 0 modulo 2^32: its last \
                 LIMIT would be 0, no bound; send one transfer outside it first",
            ));
        }
        let mut s = QueueStream {
            dir,
            stats: StreamStats {
                entries: list.len() as u32,
                ring: Some(ring),
                min_ahead: u32::MAX,
                ..StreamStats::default()
            },
            list,
            ring,
            base: 0,
            written: 0,
            sent: 0,
            live: VecDeque::new(),
            at_bound: None,
            fault: None,
        };
        let (slots, pieces) = s.lay();
        // The first window: slots from 0 in one run, pieces from 0 in one run.
        let entries = slots.into_iter().next().map(|(_, b)| b).unwrap_or_default();
        let pieces = pieces
            .into_iter()
            .next()
            .map(|(_, b)| b)
            .unwrap_or_default();
        let written = s.written;
        s.base = self.configure(
            d,
            w,
            dir,
            doorbell,
            ring.slots,
            (&entries, &pieces),
            |issued| match issued.wrapping_add(written) {
                0 => u32::MAX,
                n => n,
            },
        )?;
        Ok(s)
    }

    /// One poll of a stream: read `ISSUED`, free what E1 has sent, write the
    /// entries and pieces that now fit (posted), read the last back, then
    /// advance LIMIT to them. Refuses a count past the bound (E1 sent an
    /// entry the host had not written).
    pub fn stream_refill<T: Transport>(
        &self,
        d: &mut Device<T>,
        w: &Window,
        s: &mut QueueStream,
    ) -> Result<()> {
        let c = self.end(s.dir).0.coord();
        let sent = d.read32(w, c, queue::ISSUED)?.wrapping_sub(s.base);
        if sent > s.written {
            return Err(LinkError::Invalid(
                "E1 sent past its stream's bound (an unwritten slot)",
            ));
        }
        s.sent = sent;
        s.stats.polls += 1;
        while s.live.front().is_some_and(|&(j, _, _)| j < sent) {
            s.live.pop_front();
        }
        if !s.written_all() {
            let ahead = s.written - sent;
            s.stats.min_ahead = s.stats.min_ahead.min(ahead);
            let held = ahead == 0 && {
                let bell = self.doorbell_value(d, w, c)?;
                (bell.wrapping_sub(s.base.wrapping_add(sent + 1)) as i32) >= 0
            };
            match (held, s.at_bound) {
                (true, None) => s.at_bound = Some(Instant::now()),
                (false, Some(t)) => {
                    s.stats.stalled += t.elapsed();
                    s.at_bound = None;
                }
                _ => {}
            }
        }
        let (slots, pieces) = s.lay();
        let Some(fence) = slots.last().map(|(a, b)| a + b.len() as u64 - 4) else {
            return Ok(());
        };
        for (at, bytes) in pieces.iter().chain(&slots) {
            debug_assert!(*at >= queue::LIST && at + bytes.len() as u64 <= queue::DESCRIPTORS_END);
            d.write(w, c, *at, bytes)?;
        }
        // Posted: every word above has landed before E1 may read it.
        let _ = d.read32(w, c, fence)?;
        if s.fault != Some(StreamFault::NoAdvance) {
            d.write32(w, c, queue::LIMIT, s.bound())?;
        }
        s.stats.refills += 1;
        if let (true, Some(t)) = (s.written_all(), s.at_bound.take()) {
            s.stats.stalled += t.elapsed();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(pieces: &[u32]) -> Vec<Encoded> {
        pieces
            .iter()
            .map(|&n| Encoded {
                words: [0; 8],
                pieces: vec![[0; 4]; n as usize],
            })
            .collect()
    }

    fn stream(pieces: &[u32], ring: RingShape) -> QueueStream {
        let list = entries(pieces);
        QueueStream {
            dir: Dir::AToB,
            stats: StreamStats::default(),
            list,
            ring,
            base: 0,
            written: 0,
            sent: 0,
            live: VecDeque::new(),
            at_bound: None,
            fault: None,
        }
    }

    #[test]
    fn a_ring_splits_the_region_as_its_list_does_and_holds_its_largest_entry() {
        let region = queue::DESCRIPTORS_END - queue::LIST;
        // ~1.2 pieces an entry, Inkling's 512-row exchanges.
        let list = entries(&[1, 1, 1, 1, 2].repeat(400));
        let r = RingShape::for_list(&list).unwrap();
        assert!(queue::fits(r.slots, r.pieces));
        let used = u64::from(r.slots) * 32 + u64::from(r.pieces) * 16;
        assert!(used <= region && region - used < 32 + 16, "{r:?}");
        assert!(r.pieces * 5 >= r.slots * 6 - 6, "{r:?}");
        // One entry of 2,000 pieces: the ring holds it.
        let mut list = entries(&[1; 100]);
        list.extend(entries(&[2000]));
        let r = RingShape::for_list(&list).unwrap();
        assert!(r.pieces >= 2000 && r.slots >= 2, "{r:?}");
        // More than any ring holds.
        assert!(RingShape::for_list(&entries(&[queue::PIECES_MAX])).is_none());
    }

    #[test]
    fn pieces_are_laid_in_issue_order_and_wrap_to_the_start() {
        let ring = RingShape {
            slots: 4,
            pieces: 10,
        };
        let mut s = stream(&[4, 4, 4, 1, 3, 0, 6], ring);
        s.lay();
        // 4 + 4 fit, the third would run past 10 and 0 is live: two written.
        assert_eq!(s.written, 2);
        assert_eq!(
            s.live.iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(),
            [(0, 4), (4, 4)]
        );
        s.sent = 1;
        s.live.pop_front();
        s.lay();
        // The third wraps to 0 (free below 4); the fourth's one piece finds
        // [4, 4) full: stops, whatever slots are free.
        assert_eq!(s.written, 3);
        assert_eq!(
            s.live.iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(),
            [(4, 4), (0, 4)]
        );
        s.sent = 2;
        s.live.pop_front();
        s.lay();
        // [4, 10) free again: the fourth at 4, the fifth (3) at 5, the sixth
        // has none, the seventh (6) waits for slot room (4 slots, 2 sent).
        assert_eq!(s.written, 6);
        assert_eq!(
            s.live.iter().map(|l| (l.1, l.2)).collect::<Vec<_>>(),
            [(0, 4), (4, 1), (5, 3)]
        );
        s.sent = 3;
        s.live.pop_front();
        s.lay();
        // Six pieces: past 10 from 8, and 0..6 overlaps [4, 8): waits.
        assert_eq!(s.written, 6);
        s.sent = 6;
        s.live.clear();
        s.lay();
        assert!(s.written_all());
        assert_eq!(s.live.back().map(|l| (l.1, l.2)), Some((0, 6)));
    }

    #[test]
    fn a_slot_is_rewritten_only_once_its_entry_is_sent() {
        let ring = RingShape {
            slots: 3,
            pieces: 100,
        };
        let mut s = stream(&[0; 10], ring);
        assert_eq!(s.lay().0.len(), 1);
        assert_eq!(s.written, 3);
        s.lay();
        assert_eq!(s.written, 3, "nothing sent, nothing rewritten");
        s.sent = 2;
        let (slots, _) = s.lay();
        assert_eq!(s.written, 5);
        // Entries 3 and 4 into slots 0 and 1, one run.
        assert_eq!(slots, [(queue::LIST, vec![0; 64])]);
        s.set_fault(Some(StreamFault::SlotEarly));
        s.lay();
        assert_eq!(s.written, 6, "the mutation rewrites slot 2 a send early");
    }

    #[test]
    fn the_bound_is_never_zero() {
        let ring = RingShape::with_slots(4).unwrap();
        let mut s = stream(&[0; 6], ring);
        s.base = u32::MAX - 3;
        s.lay();
        assert_eq!(s.written, 4);
        assert_eq!(s.bound(), u32::MAX, "held one back at the wrap");
        s.sent = 4;
        s.lay();
        assert!(s.written_all());
        assert_eq!(s.bound(), 2);
        // A stream ending at count 0 is refused at its start; one short of it
        // and one past it are not.
        assert!(ends_at_zero(u32::MAX - 3, 4));
        assert!(!ends_at_zero(u32::MAX - 3, 3));
        assert!(!ends_at_zero(u32::MAX - 3, 5));
        assert!(!ends_at_zero(0, 0x1_0000));
    }
}
