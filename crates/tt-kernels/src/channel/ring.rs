//! A cross-core channel lowered to mover entries, and the checks of a hand-made list against its
//! rule. The ops' own channels are in-core streams; the gates hold the cross-core protocol to the
//! cards with this (`step242_channel_credits`, `silicon_probe_channel_credits`).

use tt_isa::dm::words;

#[cfg(doc)]
use super::Kind;
use super::MAX_DEPTH;

const MAX_REQUEST: u32 = tt_isa::noc::niu::MAX_REQUEST_BYTES;

/// Where a cross-core channel's pages wait for their consumers: a ring of `depth` slots.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Slots {
    /// In each consumer's L1, at the same address on every one.
    L1 { base: u32 },
    /// In GDDR: `channel`'s bytes from `offset`, written through `port`.
    Gddr {
        channel: u32,
        port: u32,
        offset: u32,
    },
}

/// A cross-core channel lowered to mover entries: a [`Kind::Remote`] channel (one consumer and
/// [`Slots::L1`]), a [`Kind::Broadcast`] one (several consumers, a rectangle, [`Slots::L1`]) or a
/// [`Kind::Gddr`] one ([`Slots::Gddr`]).
///
/// The producer's NC writes page `k` into slot `k % depth` and then credits every consumer's
/// `received` word ([`tt_isa::dm::op::CREDIT`], which waits for the writes' acknowledgements
/// first). A consumer waits for `received` to reach `k + 1` ([`tt_isa::dm::op::WAIT_CREDIT`]), uses
/// the page, and credits the producer's `freed` word. Before it writes page `k >= depth` over page
/// `k - depth`, the producer waits for `freed` to reach `(k + 1 - depth) x consumers`. Every count
/// starts at zero, written by the host before either side runs ([`prepare`]), and none is reset
/// by the card.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ring {
    /// The producer's tile, as the session names it.
    pub producer: (u8, u8),
    /// The consumers' tiles: one, or every tile of a rectangle.
    pub consumers: Vec<(u8, u8)>,
    pub depth: u16,
    /// Bytes a page, a multiple of 16.
    pub page_bytes: u32,
    pub slots: Slots,
    /// The credit word on every consumer that counts the pages it has been sent.
    pub received: u32,
    /// The credit word on the producer that counts the pages consumers have freed.
    pub freed: u32,
}

/// Why a ring or a list over it is refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RingError {
    /// A ring that cannot be lowered: no consumers, depth 0, a page that is not whole 16-byte
    /// units, broadcast consumers that are not one rectangle.
    #[error("{0}")]
    Invalid(String),
    /// A producer write that lands outside the slot of the page it is writing.
    #[error("entry {entry} writes page {page} outside its slot")]
    OutsideSlot { page: u32, entry: usize },
    /// A write into the slot of `page` before its consumers have freed the page the slot held.
    #[error("entry {entry} writes page {page} before its slot's last page is freed")]
    NotFreed { page: u32, entry: usize },
    /// A write into the slot of `page` after a consumer has already been credited for it: the
    /// consumer may be reading what is being written.
    #[error("entry {entry} writes page {page} after its consumers were credited for it")]
    WriteAfterCredit { page: u32, entry: usize },
    /// A credit for `page` before all of its bytes were written.
    #[error("entry {entry} credits page {page} with {written} of its {bytes} bytes written")]
    Unwritten {
        page: u32,
        written: u64,
        bytes: u64,
        entry: usize,
    },
}

impl Ring {
    /// A ring whose consumer is an Ethernet tile's E1 (`tt_isa::eth::mover::ring`,
    /// `docs/guide/multi-card.md`): `producer`'s NC writes page `k` into the tile's TX slot
    /// `k % depth` (at its translated coordinate, on NoC #1: `DataMover::set_eth_writes`) and
    /// credits its doorbell, `ring::READY`; E1 sends the slot over the link and, once the far end
    /// has written it out, credits `freed` on the producer by one. The same protocol as any
    /// [`Slots::L1`] ring, so [`Ring::send`] and [`Ring::check_send`] serve it unchanged. `None`
    /// for a tile with no translated coordinate.
    pub fn eth(
        producer: (u8, u8),
        tile: tt_isa::eth::EthTile,
        geometry: crate::link::RingGeometry,
        freed: u32,
    ) -> Option<Ring> {
        Some(Ring {
            producer,
            consumers: vec![tile.translated()?],
            // A depth past 16 bits stays one that `Ring::validate` refuses.
            depth: u16::try_from(geometry.depth).unwrap_or(u16::MAX),
            page_bytes: geometry.slot_bytes,
            slots: Slots::L1 {
                base: crate::l1::address(tt_isa::eth::mover::ring::TX_SLOTS),
            },
            received: crate::l1::address(tt_isa::eth::mover::ring::READY),
            freed,
        })
    }

    fn validate(&self) -> Result<(), RingError> {
        let invalid = |why: &str| Err(RingError::Invalid(why.into()));
        if self.consumers.is_empty() || self.depth == 0 || self.depth > MAX_DEPTH {
            return invalid("a ring needs consumers and a depth of 1 to 0x7FFF");
        }
        if self.page_bytes == 0 || self.page_bytes % 16 != 0 {
            return invalid("a page is whole 16-byte units");
        }
        if self.received % 4 != 0 || self.freed % 4 != 0 {
            return invalid("a credit word is a word");
        }
        if self.consumers.len() > 1 {
            if matches!(self.slots, Slots::Gddr { .. }) {
                return invalid("a GDDR ring has one consumer");
            }
            let (start, end) = self.rectangle();
            let tiles = (end.0 - start.0 + 1) as usize * (end.1 - start.1 + 1) as usize;
            let mut distinct = self.consumers.clone();
            distinct.sort_unstable();
            distinct.dedup();
            if distinct.len() != self.consumers.len() || tiles != distinct.len() {
                return invalid("broadcast consumers are every tile of one rectangle, once");
            }
            if self.consumers.contains(&self.producer) {
                return invalid("a multicast never reaches its sender");
            }
        }
        Ok(())
    }

    /// The consumers' bounding rectangle.
    fn rectangle(&self) -> ((u8, u8), (u8, u8)) {
        let corner = |xy: (u8, u8), pick: fn(u8, u8) -> u8| {
            (self.consumers.iter()).fold(xy, |at, c| (pick(at.0, c.0), pick(at.1, c.1)))
        };
        (
            corner((u8::MAX, u8::MAX), u8::min),
            corner((u8::MIN, u8::MIN), u8::max),
        )
    }

    /// Slot `page % depth`'s first byte: an L1 address, or a GDDR offset.
    pub fn slot(&self, page: u32) -> u32 {
        let base = match self.slots {
            Slots::L1 { base } => base,
            Slots::Gddr { offset, .. } => offset,
        };
        base + (page % u32::from(self.depth)) * self.page_bytes
    }

    fn credit_entry(at: (u8, u8), word: u32, value: u32) -> [u32; 8] {
        words::Credit {
            x: u32::from(at.0),
            y: u32::from(at.1),
            addr: word,
            value,
        }
        .encode()
    }

    fn wait_entry(word: u32, target: u32) -> [u32; 8] {
        words::WaitCredit { addr: word, target }.encode()
    }

    /// The producer's (NC's) entries that send page `page` from `from` in its own L1: the wait for
    /// its slot to be freed (from the ring's second lap), the page's writes, then a credit to each
    /// consumer.
    pub fn send(&self, page: u32, from: u32) -> Result<Vec<[u32; 8]>, RingError> {
        self.validate()?;
        let mut out = Vec::new();
        let consumers = self.consumers.len() as u32;
        if page >= u32::from(self.depth) {
            out.push(Self::wait_entry(
                self.freed,
                (page + 1 - u32::from(self.depth)) * consumers,
            ));
        }
        let slot = self.slot(page);
        let mut done = 0;
        while done < self.page_bytes {
            let len = (self.page_bytes - done).min(MAX_REQUEST);
            let (to, from) = (slot + done, from + done);
            out.push(match (self.slots, self.consumers.as_slice()) {
                (Slots::Gddr { channel, port, .. }, _) => words::Move {
                    op: words::MoveOp::Write,
                    channel,
                    port,
                    offset: to,
                    l1: from,
                    len,
                }
                .encode(),
                (Slots::L1 { .. }, [one]) => words::L1Write {
                    x: u32::from(one.0),
                    y: u32::from(one.1),
                    to,
                    from,
                    len,
                }
                .encode(),
                (Slots::L1 { .. }, _) => {
                    let (start, end) = self.rectangle();
                    let corners = words::Corners { start, end };
                    words::L1Multicast {
                        tell: 0,
                        corners,
                        to,
                        from,
                        len,
                        run: 0,
                    }
                    .encode()
                }
            });
            done += len;
        }
        for &consumer in &self.consumers {
            out.push(Self::credit_entry(consumer, self.received, 1));
        }
        Ok(out)
    }

    /// [`Ring::send`] for pages `first..first + n` of a one-consumer ring at once, page `first + j`
    /// from `from + j * page_bytes`: one wait for the last page's slot to be freed, every page's
    /// writes, then **one** credit of `n` (`dm::op::CREDIT` waits for every write's
    /// acknowledgement before its atomic, T7, so a credit a page cost the producer that wait a page:
    /// `silicon_bench_eth_ring`). `n` at most the depth.
    pub fn send_batch(&self, first: u32, n: u32, from: u32) -> Result<Vec<[u32; 8]>, RingError> {
        self.validate()?;
        if self.consumers.len() != 1 || n == 0 || n > u32::from(self.depth) {
            return Err(RingError::Invalid(
                "a batch is 1..=depth pages of a one-consumer ring".into(),
            ));
        }
        let last = first + n - 1;
        let mut out = Vec::new();
        if last >= u32::from(self.depth) {
            out.push(Self::wait_entry(
                self.freed,
                last + 1 - u32::from(self.depth),
            ));
        }
        for j in 0..n {
            let mut page = self.send(first + j, from + j * self.page_bytes)?;
            // Each page's own wait and credit go: the batch has one of each.
            page.retain(|e| e[0] != tt_isa::dm::op::WAIT_CREDIT && e[0] != tt_isa::dm::op::CREDIT);
            out.extend(page);
        }
        out.push(Self::credit_entry(self.consumers[0], self.received, n));
        Ok(out)
    }

    /// A consumer's wait for page `page`.
    pub fn receive(&self, page: u32) -> [u32; 8] {
        Self::wait_entry(self.received, page + 1)
    }

    /// A GDDR ring's consumer (B): the wait for page `page`, then its reads into `to`.
    pub fn fetch(&self, page: u32, to: u32) -> Result<Vec<[u32; 8]>, RingError> {
        self.validate()?;
        let Slots::Gddr { channel, port, .. } = self.slots else {
            return Err(RingError::Invalid(
                "only a GDDR ring's page is fetched".into(),
            ));
        };
        let mut out = vec![self.receive(page)];
        let slot = self.slot(page);
        let mut done = 0;
        while done < self.page_bytes {
            let len = (self.page_bytes - done).min(MAX_REQUEST);
            out.push(
                words::Move {
                    op: words::MoveOp::Read,
                    channel,
                    port,
                    offset: slot + done,
                    l1: to + done,
                    len,
                }
                .encode(),
            );
            done += len;
        }
        Ok(out)
    }

    /// A consumer's credit to the producer once it has finished with a page.
    pub fn free(&self) -> [u32; 8] {
        Self::credit_entry(self.producer, self.freed, 1)
    }

    /// Check a producer's entries against the ring's protocol, page by page from page 0: each
    /// page's writes land in its slot, after the slot's last page was freed and before any consumer
    /// is credited for it, and every byte of a page is written before its first credit. Entries
    /// that neither write the ring nor credit or wait on its words are other work and pass.
    pub fn check_send(&self, entries: &[[u32; 8]]) -> Result<(), RingError> {
        self.validate()?;
        let consumers = self.consumers.len() as u32;
        let depth = u32::from(self.depth);
        let ring = {
            let base = u64::from(self.slot(0));
            base..base + u64::from(depth) * u64::from(self.page_bytes)
        };
        // The page being written: the first not yet credited to every consumer.
        let mut page = 0u32;
        // Consumers credited for `page` so far.
        let mut credited = 0u32;
        let mut written = 0u64;
        // Pages freed by every consumer, as far as the producer has waited.
        let mut freed = 0u32;
        // One consumer only: bytes written into the pages after `page` (`ahead[j]` is page
        // `page + 1 + j`'s), each into a slot already freed, for a credit of several pages
        // ([`Ring::send_batch`]).
        let single = consumers == 1;
        let mut ahead: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
        let ours = |x: u32, y: u32| self.consumers.contains(&(x as u8, y as u8));
        for (entry, e) in entries.iter().enumerate() {
            let target = match self.slots {
                Slots::Gddr { channel, .. } => words::Move::of(e)
                    .filter(|m| m.op.writes() && m.channel == channel)
                    .map(|m| (m.offset, m.len)),
                Slots::L1 { .. } => match words::L1Write::of(e) {
                    Some(w) => ours(w.x, w.y).then_some((w.to, w.len)),
                    None => words::L1Multicast::of(e).map(|m| (m.to, m.len)),
                },
            };
            if let Some((at, len)) = target.map(|(at, len)| (u64::from(at), u64::from(len))) {
                if at + len <= ring.start || at >= ring.end {
                    continue;
                }
                let bytes = u64::from(self.page_bytes);
                // Below the ring's depth: `at` is before its end.
                let index = ((at.max(ring.start) - ring.start) / bytes) as u32;
                let slot = ring.start + u64::from(index) * bytes;
                if at < slot || at + len > slot + bytes {
                    return Err(RingError::OutsideSlot { page, entry });
                }
                if index != page % depth {
                    // One consumer: a later page's slot, already freed, written ahead of a credit
                    // for several pages.
                    let k = (index + depth - page % depth) % depth;
                    if single && credited == 0 && page + k < freed + depth {
                        let j = (k - 1) as usize;
                        if ahead.len() <= j {
                            ahead.resize(j + 1, 0);
                        }
                        ahead[j] += len;
                        continue;
                    }
                    // The slot of an earlier page, credited already: unless its consumers freed
                    // it, they may be reading it.
                    let back = (page % depth + depth - index) % depth;
                    return Err(match page.checked_sub(back) {
                        Some(earlier) if earlier >= freed => RingError::WriteAfterCredit {
                            page: earlier,
                            entry,
                        },
                        _ => RingError::OutsideSlot { page, entry },
                    });
                }
                if page >= depth && freed < page + 1 - depth {
                    return Err(RingError::NotFreed { page, entry });
                }
                if credited > 0 {
                    return Err(RingError::WriteAfterCredit { page, entry });
                }
                written += len;
                continue;
            }
            if let Some(wait) = words::WaitCredit::of(e).filter(|w| w.addr == self.freed) {
                freed = freed.max(wait.target / consumers);
            }
            let sent = words::Credit::of(e).filter(|c| c.addr == self.received && ours(c.x, c.y));
            if let Some(words::Credit { value: pages, .. }) = sent {
                if written < u64::from(self.page_bytes) {
                    return Err(RingError::Unwritten {
                        page,
                        written,
                        bytes: u64::from(self.page_bytes),
                        entry,
                    });
                }
                if single && pages > 1 {
                    // A credit for several pages: each of the next ones whole too.
                    for j in 0..(pages - 1) as usize {
                        let bytes = ahead.get(j).copied().unwrap_or(0);
                        if bytes < u64::from(self.page_bytes) {
                            return Err(RingError::Unwritten {
                                page: page + 1 + j as u32,
                                written: bytes,
                                bytes: u64::from(self.page_bytes),
                                entry,
                            });
                        }
                    }
                    page += pages;
                    written = 0;
                    for _ in 0..pages - 1 {
                        ahead.pop_front();
                    }
                    written += ahead.pop_front().unwrap_or(0);
                    continue;
                }
                credited += pages;
                if credited >= consumers {
                    page += 1;
                    credited = 0;
                    written = ahead.pop_front().unwrap_or(0);
                }
            }
        }
        Ok(())
    }
}

/// A mover held at a credit wait ([`tt_isa::dm::op::WAIT_CREDIT`]): the word's count and the target
/// it waits for. Credits that never come stall a consumer; they never let it race.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Stall {
    pub word: u32,
    pub have: u32,
    pub want: u32,
}

/// Whether `mover` on `tile` is held at the credit wait `wait`, which the host queued, as its
/// wait reason ([`tt_isa::dataflow::WAIT_REASON`]) and the word say: `Some` with the count it has.
pub fn stalled<T: tt_device::Transport, N: tt_isa::noc::NocId>(
    d: &mut tt_device::Device<T>,
    w: &tt_device::Window,
    tile: tt_isa::noc::NocCoord<N>,
    mover: tt_isa::dm::Mover,
    wait: words::WaitCredit,
) -> Result<Option<Stall>, tt_device::TransportError> {
    use tt_isa::dataflow::{CREDIT_WAIT, WAIT_REASON};

    let actor = if mover == tt_isa::dm::Mover::B { 0 } else { 4 };
    let reason = d.read32(w, tile, WAIT_REASON + actor * 4)?;
    let have = d.read32(w, tile, u64::from(wait.addr))?;
    let reached = (have.wrapping_sub(wait.target) as i32) >= 0;
    Ok((reason == CREDIT_WAIT && !reached).then_some(Stall {
        word: wait.addr,
        have,
        want: wait.target,
    }))
}

/// Make `tile` ready for a cross-core channel's entries: each of its credit `words` zero, and its
/// abort word ([`tt_isa::dataflow::ABORT`]) clear, since a credit wait outside a packet reads it and
/// silicon keeps L1 between programs and processes. Before either side of the channel runs.
pub fn prepare<T: tt_device::Transport, N: tt_isa::noc::NocId>(
    d: &mut tt_device::Device<T>,
    w: &tt_device::Window,
    tile: tt_isa::noc::NocCoord<N>,
    words: &[u32],
) -> Result<(), tt_device::TransportError> {
    for &word in words {
        d.write32(w, tile, u64::from(word), 0)?;
    }
    d.write32(w, tile, tt_isa::dataflow::ABORT, 0)
}
