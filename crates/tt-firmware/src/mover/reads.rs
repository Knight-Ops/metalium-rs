//! RISCV B's NoC requests: reads of GDDR and of L1, those of an op record planned, and the moves to and
//! from host memory.

use super::prefetch::READ_TXN;
use super::records::record_entry;
use super::TXN;
use tt_firmware::{noc, LocalCell};
use tt_isa::dm::{self, op, record, Descriptor, Entry, MoverError};
use tt_isa::noc::niu::{DramMove, Niu, TxnId};

/// RISCV B's record expansion ([`record::expand_reads_into`]): a plain read of one request (each of
/// a gather's tiles, which arrive as their words, [`record::Sink::read`]) goes straight to the NoC
/// ([`dm::ReadPlan`]: the general path's checks and request, made from values the record's reads
/// share); every other entry runs as an entry.
pub(super) struct PlannedReads {
    pub(super) me: (u8, u8),
    pub(super) usable: u32,
    pub(super) txn: TxnId,
    pub(super) plan: dm::ReadPlan,
    /// The chip's endpoints, read in place in local data RAM ([`read_table`]).
    pub(super) table: &'static dm::ReadTable,
    /// What a `profile` image's gather probe skips (`dm::PROBE_GATHER`): only there.
    #[cfg(feature = "profile")]
    pub(super) probe: dm::probe_gather::Skip,
}

#[cfg(feature = "profile")]
impl PlannedReads {
    /// A tile read under the gather probe (`dm::PROBE_GATHER`, a `profile` image's): its request
    /// made without the checks, or made and not issued, or neither. Out of line, so the probe
    /// moves nothing in the path it measures.
    #[cold]
    #[inline(never)]
    fn probed(
        &mut self,
        channel: u32,
        port: u32,
        offset: u32,
        to: u32,
        len: u32,
    ) -> Result<(), MoverError> {
        use dm::probe_gather::Skip;
        if self.probe.contains(Skip::REQUEST) {
            return Ok(());
        }
        let r = if self.probe.contains(Skip::CHECKS) {
            self.plan.read_unchecked(channel, port, offset, to, len)
        } else {
            self.plan.read(channel, port, offset, to, len)?
        };
        match r {
            Some(r) if !self.probe.contains(Skip::ISSUE) => noc::issue_dram_read(r, self.txn),
            Some(_) => {}
            None => return Err(MoverError::RANGE),
        }
        Ok(())
    }
}

/// B's read endpoints ([`dm::ReadTable`], the chip's alone, whatever the tile or read ID): made
/// in [`super::firmware_main`] for the chip's usable channels and read in place by every record's tile
/// reads ([`read_table`]). In local data RAM: B has no data cache, and a table kept in L1 and
/// copied into each record's sink cost Inkling 2 Mini's decode step 0.4 ms (2026-11-28,
/// `docs/learnings/performance-log.md`).
#[link_section = ".local"]
pub(super) static READ_TABLE: LocalCell<dm::ReadTable> = LocalCell::new(dm::ReadTable::EMPTY);

/// The read table for `usable` ([`READ_TABLE`]): one word compared, and remade only for other
/// channels than it was made for (never, after [`super::firmware_main`]'s).
#[inline(always)]
pub(super) fn read_table(usable: u32) -> &'static dm::ReadTable {
    // SAFETY: not held past this line.
    if unsafe { READ_TABLE.borrow() }.usable() != usable {
        remake_read_table(usable);
    }
    // SAFETY: the cell is written only just above and in [`super::firmware_main`], before the first list. A
    // record's sink asks for the channels every list runs with, so none is remade while one reads it.
    unsafe { READ_TABLE.borrow() }
}

#[cold]
#[inline(never)]
fn remake_read_table(usable: u32) {
    READ_TABLE.set(dm::ReadTable::new(usable));
}

/// A gather row's whole tiles ([`record::Sink::row`]) as RISCV B reads them: one small function,
/// its state in registers, each tile's request made from the read table and issued. The same
/// reads in the same order, refused where the per-tile path refuses.
#[inline(never)]
fn planned_row(
    sink: &mut PlannedReads,
    cursor: &mut record::Cursor<'_>,
    count: u32,
    port0: u32,
    to: u32,
    len: u32,
) -> Result<(), MoverError> {
    const PORTS: u32 = tt_isa::dram::PORTS as u32;
    let mut port = port0 % PORTS;
    for k in 0..count {
        let (ch, off) = cursor.next_with_slot(u64::from(len))?;
        let at = to + k * len;
        match sink.plan.read_from(sink.table, ch, port, off, at, len)? {
            Some(r) => noc::issue_dram_read(r, sink.txn),
            None => record::Sink::entry(sink, [op::READ, ch, port, off, at, len, 0, 0])?,
        }
        port = if port + 1 == PORTS { 0 } else { port + 1 };
    }
    Ok(())
}

impl record::Sink for PlannedReads {
    /// Out of line: every one of a record's entries but a gather's tile reads comes here, from
    /// some thirty places in the expansion, which inlined copies of it grew by ~5 KiB -- moving
    /// the per-chunk code after it, which cost a product with no reads at all 14% (B's
    /// instruction cache is ~4 KiB, `sections.x`).
    #[inline(never)]
    fn entry(&mut self, e: [u32; 8]) -> Result<(), MoverError> {
        match self.plan.request(&e)? {
            Some(r) => {
                noc::issue_dram_read(r, self.txn);
                Ok(())
            }
            None => record_entry(self.me, self.usable, e),
        }
    }

    #[inline(always)]
    fn read(
        &mut self,
        channel: u32,
        port: u32,
        offset: u32,
        to: u32,
        len: u32,
    ) -> Result<(), MoverError> {
        #[cfg(feature = "profile")]
        if crate::GATHER_PROBE && self.probe != dm::probe_gather::Skip::empty() {
            return self.probed(channel, port, offset, to, len);
        }
        match self
            .plan
            .read_from(self.table, channel, port, offset, to, len)?
        {
            Some(r) => {
                noc::issue_dram_read(r, self.txn);
                Ok(())
            }
            None => self.entry([op::READ, channel, port, offset, to, len, 0, 0]),
        }
    }

    #[inline(always)]
    fn row(
        &mut self,
        cursor: &mut record::Cursor<'_>,
        count: u32,
        port0: u32,
        to: u32,
        len: u32,
    ) -> Result<(), MoverError> {
        // The gather probe takes the tiles one at a time, as before the row's own path.
        #[cfg(feature = "profile")]
        if crate::GATHER_PROBE && self.probe != dm::probe_gather::Skip::empty() {
            const PORTS: u32 = tt_isa::dram::PORTS as u32;
            let mut port = port0 % PORTS;
            for k in 0..count {
                let (ch, off) = cursor.next_with_slot(u64::from(len))?;
                record::Sink::read(self, ch, port, off, to + k * len, len)?;
                port = if port + 1 == PORTS { 0 } else { port + 1 };
            }
            return Ok(());
        }
        planned_row(self, cursor, count, port0, to, len)
    }
}

/// A list's `READ_L1` entry `w` on RISCV B, first thing in [`super::exec::exec`]: decoded by its own arm of
/// `Entry::decode` (`Entry::decode_l1`, so the two refuse alike), then [`read_l1_at`].
#[link_section = ".text.hot"]
#[inline(never)]
pub(super) fn read_l1(me: (u8, u8), w: &[u32; 8]) -> Result<(), MoverError> {
    match Entry::decode_l1(*w)? {
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => read_l1_at(me, (x, y), from, to, len),
        _ => Err(MoverError::OP),
    }
}

/// A decoded `READ_L1`'s one request: `len` bytes of tile `at`'s L1 at `from` to this tile's at
/// `to`, encoded with `Command::Read`'s registers and checks (`DramRequest::l1_read`) and issued
/// from arguments as a GDDR read is ([`noc::issue_l1_read`]), not through a register array.
#[inline(always)]
pub(super) fn read_l1_at(
    me: (u8, u8),
    at: (u8, u8),
    from: u32,
    to: u32,
    len: u32,
) -> Result<(), MoverError> {
    use tt_isa::noc::niu::{DramRequest, Endpoint};
    let txn = READ_TXN.get();
    let from = Endpoint {
        x: at.0,
        y: at.1,
        addr: from,
    };
    let r = DramRequest::l1_read(from, to, len, me, txn).map_err(|_| MoverError::ALIGNMENT)?;
    noc::issue_l1_read(r, txn);
    Ok(())
}

/// A list's plain READ entry `w` on RISCV B: checked and encoded once by
/// [`dm::ReadPlan::read_from`], the endpoint looked up, as a record's tile reads are. A read of no
/// bytes or of more than one request goes to [`read_general`], which refuses or splits it.
/// Every refusal is `Entry::decode`'s, code for code (`tt_isa::dm`'s tests hold the two equal).
#[inline(always)]
pub(super) fn read_one(me: (u8, u8), usable: u32, w: &[u32; 8]) -> Result<(), MoverError> {
    let txn = READ_TXN.get();
    let plan = dm::ReadPlan::new(usable, me, txn);
    match plan.read_from(read_table(usable), w[1], w[2], w[3], w[4], w[5])? {
        Some(r) => noc::issue_dram_read(r, txn),
        None => return read_general(me, usable, w, txn),
    }
    Ok(())
}

/// A plain READ by the general path: decoded ([`Descriptor::decode`]), then a whole move: the
/// prefetch's reads, and what a record's or a list's plan leaves.
#[cold]
#[inline(never)]
pub(super) fn read_general(
    me: (u8, u8),
    usable: u32,
    w: &[u32; 8],
    txn: TxnId,
) -> Result<(), MoverError> {
    let d = Descriptor::decode(usable, op::READ, w[1], w[2], w[3], w[4], w[5])?;
    read_move(me, d, txn)
}

/// A checked descriptor's read on RISCV B, of any length: through the port of its channel that
/// NoC #0 owns, in requests of at most 16 KiB.
#[inline(never)]
pub(super) fn read_move(me: (u8, u8), d: Descriptor, txn: TxnId) -> Result<(), MoverError> {
    let port = d.range.channel().port_for(Niu::Noc0, d.port);
    let mv = DramMove::new(d.range, port, d.l1, false, me, txn, Niu::Noc0)
        .map_err(|_| MoverError::ALIGNMENT)?;
    for r in mv.words() {
        noc::issue_dram_read(r, txn);
    }
    Ok(())
}

/// `dm::op::HOST_READ` / `HOST_WRITE`: the move's requests to the PCIe tile,
/// in flight like any other move's.
#[cold]
#[inline(never)]
pub(super) fn host_move(me: (u8, u8), write: bool, host_lo: u32, host_hi: u32, l1: u32, len: u32) {
    let mv = tt_isa::noc::niu::HostMove {
        host_lo,
        host_hi,
        l1,
        len,
        write,
        me,
        txn: TXN,
    };
    for r in mv.words() {
        noc::issue_host(r, TXN);
    }
}
