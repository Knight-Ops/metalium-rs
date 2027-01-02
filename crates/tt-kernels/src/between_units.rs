//! What a unit's data movers do with the other units of an op: bytes copied between their L1s, and
//! the counts by which one learns that another's are there, or that its slots are free again.

use tt_isa::dm::{credit_word, words, CREDIT_WORDS, MCAST_RUN_ACKS};
use tt_isa::noc::niu::MAX_REQUEST_BYTES;

use crate::job::Entry;

/// A unit by its tile.
pub(crate) type At = (u8, u8);

/// A rectangle of tiles by its corners ([`crate::residency::rectangles`]).
pub(crate) type Rect = (At, At);

/// One of the credit words every tile has ([`tt_isa::dm::CREDITS`]): a count that other units' lists
/// raise and this unit's wait for. An op leaves each word it counts in at zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CreditSlot(u32);

impl CreditSlot {
    /// Word `n` of a tile's.
    pub(crate) const fn new(n: u32) -> Self {
        assert!(n < CREDIT_WORDS, "a tile has no such credit word");
        CreditSlot(n)
    }

    /// Which of a tile's words it is.
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }

    /// Where it lies, on every tile.
    pub(crate) fn address(self) -> u32 {
        credit_word(self.0)
    }

    /// `n` more in `unit`'s word, once everything this list wrote or read before has landed.
    pub(crate) fn add(self, (x, y): At, n: u32) -> Entry {
        words::Credit {
            x: u32::from(x),
            y: u32::from(y),
            addr: self.address(),
            value: n,
        }
        .encode()
    }

    /// `n` less in `unit`'s word: its return to zero, after the last wait on it.
    pub(crate) fn take(self, unit: At, n: u32) -> Entry {
        self.add(unit, n.wrapping_neg())
    }

    /// Waits until this unit's word has reached `n`.
    pub(crate) fn wait(self, n: u32) -> Entry {
        words::WaitCredit {
            addr: self.address(),
            target: n,
        }
        .encode()
    }

    /// This unit's word set on every tile of `rect`: a count a unit keeps for others that all wait for
    /// the same.
    pub(crate) fn show(self, rect: Rect) -> Entry {
        multicast(rect, self.address(), self.address(), 16)
    }

    /// [`multicast`], then one more in this unit's word and [`CreditSlot::show`], as one entry: the count
    /// says that the bytes have landed. No other unit may count in the word meanwhile.
    pub(crate) fn tell_after(self, rect: Rect, from: u32, to: u32, bytes: u32) -> Entry {
        send(rect, from, to, bytes, 0, self.address())
    }
}

/// `bytes` at `from` in this unit's L1 written to `to` on every tile of `rect`.
pub(crate) fn multicast(rect: Rect, from: u32, to: u32, bytes: u32) -> Entry {
    send(rect, from, to, bytes, 0, 0)
}

/// [`multicast`] whose acknowledgements the entry after it waits for: one of a run.
pub(crate) fn multicast_in_run(rect: Rect, from: u32, to: u32, bytes: u32) -> Entry {
    send(rect, from, to, bytes, MCAST_RUN_ACKS, 0)
}

fn send((start, end): Rect, from: u32, to: u32, len: u32, run: u32, tell: u32) -> Entry {
    let corners = words::Corners { start, end };
    words::L1Multicast {
        corners,
        tell,
        to,
        from,
        len,
        run,
    }
    .encode()
}

/// `bytes` at `from` in `unit`'s L1 copied to `to` in this unit's, a request an entry.
pub(crate) fn copy_from((x, y): At, from: u32, to: u32, bytes: u32) -> impl Iterator<Item = Entry> {
    requests(bytes).map(move |(off, len)| {
        let (from, to) = (from + off, to + off);
        words::L1Read {
            x: u32::from(x),
            y: u32::from(y),
            from,
            to,
            len,
        }
        .encode()
    })
}

/// `bytes` at `from` in this unit's L1 copied to `to` in `unit`'s, a request an entry.
pub(crate) fn copy_to((x, y): At, from: u32, to: u32, bytes: u32) -> impl Iterator<Item = Entry> {
    requests(bytes).map(move |(off, len)| {
        let (from, to) = (from + off, to + off);
        words::L1Write {
            x: u32::from(x),
            y: u32::from(y),
            to,
            from,
            len,
        }
        .encode()
    })
}

/// `bytes` cut into requests the NoC takes: each one's offset and length.
fn requests(bytes: u32) -> impl Iterator<Item = (u32, u32)> {
    let most = MAX_REQUEST_BYTES;
    let cut = move |off: u32| (off, (bytes - off).min(most));
    (0..bytes).step_by(most as usize).map(cut)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_isa::dm::Entry as Decoded;

    /// Each entry means what its maker says, as the mover reads it: where a copy comes from and where
    /// it goes are two numbers of one kind.
    #[test]
    fn the_mover_reads_what_each_entry_says() {
        let (unit, from, to) = ((3, 4), 0x2_0000, 0x3_0000);
        let decode = |e: Entry| Decoded::decode(0xff, e).expect("an entry the mover takes");
        let copies: Vec<Entry> = copy_from(unit, from, to, MAX_REQUEST_BYTES + 64).collect();
        assert_eq!(copies.len(), 2);
        let max = MAX_REQUEST_BYTES;
        assert_eq!(copies[1][3..6], [from + max, to + max, 64]);
        let Decoded::L1Read { from: f, to: t, .. } = decode(copies[0]) else {
            panic!("{:?}", copies[0])
        };
        assert_eq!((f, t), (from, to));
        let sent: Vec<Entry> = copy_to(unit, from, to, 64).collect();
        let Decoded::L1Write { from: f, to: t, .. } = decode(sent[0]) else {
            panic!("{:?}", sent[0])
        };
        assert_eq!((sent.len(), f, t), (1, from, to));
        for (entry, in_run) in [
            (multicast(((1, 2), (3, 4)), from, to, 64), false),
            (multicast_in_run(((1, 2), (3, 4)), from, to, 64), true),
        ] {
            let Decoded::L1Multicast {
                from: f,
                to: t,
                run,
                ..
            } = decode(entry)
            else {
                panic!("{entry:?}")
            };
            assert_eq!((f, t, run), (from, to, in_run));
        }
    }

    #[test]
    fn what_is_taken_undoes_what_was_added() {
        let word = CreditSlot::new(CREDIT_WORDS - 1);
        let (up, down) = (word.add((1, 2), 7), word.take((1, 2), 7));
        assert_eq!(up[..4], down[..4]);
        assert_eq!(up[4].wrapping_add(down[4]), 0);
        assert_eq!(word.wait(7)[1], word.address());
    }
}
