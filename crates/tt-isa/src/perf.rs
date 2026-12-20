//! A Tensix tile's hardware performance counters: five banks in the debug block, and the counters each
//! NoC interface keeps of its requests ([`niu`]).
//!
//! The banks' addresses and selects are tt-metal's (`tt-llk/tools/include/perf_counters/registers.h` and
//! `blackhole.h`, whose notes say each select was read on Blackhole silicon); no page of the ISA
//! documentation gives them. On our card 0 every one of these registers has answered, and each bank
//! counted the cycles between its start and its stop (runs 1797796891 and 1797796892,
//! `tt-tests/tests/probe_counters.rs`). That a select shows the counter tt-metal names for it is still
//! **`UNVERIFIED` here**.
//!
//! **Unpack's and Pack's outputs are one readout, and the select decides whose window it shows.** Measured
//! here, on card 0: under selects 0 to 10 both banks' cycles are the unpack bank's window, and under 11 to
//! 18 both are the pack bank's (run 1797799471, every select of both banks). Before that, Pack's cycles
//! under select 0 were Unpack's in all 32 reads of run 1797798726, and in run 1797796893 select 18 showed
//! Pack's own. So a select of the other bank's slices, set on either bank, shows the other bank. Pack is
//! armed and read under one of its own ([`Bank::own_mode`]); Unpack's are 0 to 10. No bank's first read is
//! stale (all five right at the first read, after the stops and after the selects), and a bank's cycles can
//! be read while it counts: they rise, about 55 cycles a read apart (run 1797799473).
//!
//! The debug block holds resets and reset vectors beside the counters, so nothing outside this module's
//! two lists may be sampled: [`may_read`] and [`may_write`].

use crate::tensix::DEBUG_REGS_BASE;

pub mod probe;

/// The registers of one bank. All of it counts at once, over one window; `count` shows one of its
/// counters at a time, the one `mode` selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Regs {
    /// The reference period; [`PERIOD_MAX`] never ends the window by itself.
    pub period: u64,
    /// The select in bits 8 and up, and the mode: 0 counts until stopped.
    pub mode: u64,
    /// [`START`] and [`STOP`], each on its rising edge. A start zeroes the counts.
    pub control: u64,
    /// The cycles of the window.
    pub cycles: u64,
    /// The selected counter.
    pub count: u64,
}

pub const PERIOD_MAX: u32 = u32::MAX;
pub const START: u32 = 1;
pub const STOP: u32 = 2;

/// The bits of [`L1_MUX`] that choose which eight L1 ports [`Bank::L1`] counts, while it counts. The
/// register's low bits select the debug bus: read, change, write.
pub const L1_MUX: u64 = DEBUG_REGS_BASE + 0x218;
pub const L1_MUX_SHIFT: u32 = 4;
pub const L1_MUX_MASK: u32 = 7 << L1_MUX_SHIFT;

/// `RISCV_DEBUG_REG_DBG_FEATURE_DISABLE`, which tt-metal zeroes before it counts (bit 3 switches
/// randomized L1 arbitration). Read only here: the counters are of the tile as it runs.
pub const FEATURE_DISABLE: u64 = DEBUG_REGS_BASE + 0x68;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bank {
    /// Each thread's instructions and what they wait for.
    Threads,
    /// Cycles of arithmetic.
    Math,
    /// The unpackers, and the math instructions ready to go.
    Unpack,
    /// Requests and grants of eight L1 ports ([`L1_MUX`]).
    L1,
    Pack,
}

impl Bank {
    pub const ALL: [Bank; 5] = [
        Bank::Threads,
        Bank::Math,
        Bank::Unpack,
        Bank::L1,
        Bank::Pack,
    ];

    pub const fn regs(self) -> Regs {
        let (control, out) = match self {
            Bank::Threads => (0x00, 0x100),
            Bank::Math => (0x18, 0x120),
            Bank::Unpack => (0x0C, 0x108),
            Bank::L1 => (0x30, 0x118),
            Bank::Pack => (0xF0, 0x110),
        };
        Regs {
            period: DEBUG_REGS_BASE + control,
            mode: DEBUG_REGS_BASE + control + 4,
            control: DEBUG_REGS_BASE + control + 8,
            cycles: DEBUG_REGS_BASE + out,
            count: DEBUG_REGS_BASE + out + 4,
        }
    }

    /// The `mode` word to arm the bank with: a select of its own, so that its cycles are its own. Selects
    /// 0 to 10 are Unpack's and 11 to 18 Pack's, whichever of the two banks they are set on (see the
    /// module's notes).
    pub const fn own_mode(self) -> u32 {
        match self {
            Bank::Pack => Counter::PACKER.mode_word(),
            Bank::Threads | Bank::Math | Bank::Unpack | Bank::L1 => 0,
        }
    }
}

/// One counter: its bank, its select, and for [`Bank::L1`] the position of [`L1_MUX`] it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counter {
    pub bank: Bank,
    pub select: u16,
    pub mux: Option<u8>,
}

impl Counter {
    const fn of(bank: Bank, select: u16) -> Counter {
        Counter {
            bank,
            select,
            mux: None,
        }
    }

    const fn l1(mux: u8, port: u16) -> Counter {
        Counter {
            bank: Bank::L1,
            select: port,
            mux: Some(mux),
        }
    }

    /// An L1 port's grants, where `self` counts its requests: their difference is the cycles it was
    /// refused.
    pub const fn granted(self) -> Counter {
        Counter {
            select: self.select | 256,
            ..self
        }
    }

    /// The word that shows it, for its bank's `mode` register.
    pub const fn mode_word(self) -> u32 {
        (self.select as u32) << 8
    }

    /// Cycles the matrix unit, the SFPU, or either worked.
    pub const FPU: Counter = Counter::of(Bank::Math, 0);
    pub const SFPU: Counter = Counter::of(Bank::Math, 1);
    pub const MATH: Counter = Counter::of(Bank::Math, 257);
    /// Math had its operands; started an instruction; had one to start.
    pub const SOURCE_READY: Counter = Counter::of(Bank::Unpack, 0);
    pub const MATH_STARTED: Counter = Counter::of(Bank::Unpack, 3);
    pub const MATH_AVAILABLE: Counter = Counter::of(Bank::Unpack, 4);
    pub const UNPACK_A: Counter = Counter::of(Bank::Unpack, 7);
    pub const UNPACK_B: Counter = Counter::of(Bank::Unpack, 8);
    pub const PACKER: Counter = Counter::of(Bank::Pack, 18);
    /// Cycles a thread's next instruction was held back.
    pub const STALLED: [Counter; 3] = [
        Counter::of(Bank::Threads, 24),
        Counter::of(Bank::Threads, 25),
        Counter::of(Bank::Threads, 26),
    ];
    pub const WAIT_SRC_A: Counter = Counter::of(Bank::Threads, 29);
    pub const WAIT_SRC_B: Counter = Counter::of(Bank::Threads, 30);
    /// Math, and the packer's thread, waiting for a semaphore to rise from zero.
    pub const WAIT_SEMAPHORE_MATH: Counter = Counter::of(Bank::Threads, 44);
    pub const WAIT_SEMAPHORE_PACK: Counter = Counter::of(Bank::Threads, 53);
    /// Requests of L1 ports: the unpacker's, the packer's, then each NoC's: what this tile's own
    /// transfers bring or send, and what other tiles ask of it.
    pub const L1_UNPACK_A: Counter = Counter::l1(0, 0);
    pub const L1_PACKER: Counter = Counter::l1(1, 0);
    pub const L1_NOC0_OWN: [Counter; 2] = [Counter::l1(0, 4), Counter::l1(0, 5)];
    pub const L1_NOC0_OTHERS: [Counter; 2] = [Counter::l1(0, 6), Counter::l1(0, 7)];
    pub const L1_NOC1_OWN: [Counter; 2] = [Counter::l1(1, 4), Counter::l1(1, 5)];
    pub const L1_NOC1_OTHERS: [Counter; 2] = [Counter::l1(1, 6), Counter::l1(1, 7)];
}

/// The counters a tile's NoC interfaces keep (`BlackholeA0/NoC/Counters.md`). They run always, need no
/// start, and only their differences mean anything.
pub mod niu {
    /// Counter `index` of NoC `noc`'s interface.
    pub const fn counter(noc: u8, index: u8) -> u64 {
        0xFFB2_0200 + noc as u64 * 0x1_0000 + index as u64 * 4
    }

    pub const WRITE_ACKS: u8 = 1;
    pub const READ_RESPONSES: u8 = 2;
    /// Data words of 64 bytes that landed.
    pub const READ_WORDS: u8 = 3;
    pub const READS_SENT: u8 = 5;
    pub const WRITE_WORDS_SENT: u8 = 8;
    /// The first of sixteen, one a transaction id, eight bits each: requests not yet answered.
    pub const OUTSTANDING: u8 = 16;
    pub const SERVED_READS: u8 = 50;
    pub const SERVED_WORDS: u8 = 51;

    /// Is `index` one of the counters named here?
    pub const fn named(index: u8) -> bool {
        matches!(
            index,
            WRITE_ACKS | READ_RESPONSES | READ_WORDS | READS_SENT | WRITE_WORDS_SENT | OUTSTANDING
                ..=31 | SERVED_READS | SERVED_WORDS
        )
    }
}

/// May a profile read `addr`? The banks' registers, [`L1_MUX`], [`FEATURE_DISABLE`], the wall clock and the
/// NoC counters [`niu`] names; nothing else, whole words only.
pub fn may_read(addr: u64) -> bool {
    use crate::tensix::timestamper::{WALL_CLOCK_H, WALL_CLOCK_L};
    let niu = |noc: u8| {
        let base = niu::counter(noc, 0);
        addr >= base && (addr - base) % 4 == 0 && (addr - base) / 4 < 64 && {
            niu::named(((addr - base) / 4) as u8)
        }
    };
    may_write(addr)
        || matches!(addr, FEATURE_DISABLE | WALL_CLOCK_L | WALL_CLOCK_H)
        || Bank::ALL.iter().any(|b| {
            let r = b.regs();
            addr == r.cycles || addr == r.count
        })
        || niu(0)
        || niu(1)
}

/// May a profile write `addr`? Only what arms, selects and stops the banks.
pub fn may_write(addr: u64) -> bool {
    addr == L1_MUX
        || Bank::ALL.iter().any(|b| {
            let r = b.regs();
            addr == r.period || addr == r.mode || addr == r.control
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every address is tt-metal's, written out here on its own.
    #[test]
    fn the_banks_are_where_tt_metal_has_them() {
        let want = [
            [0x00, 0x04, 0x08, 0x100, 0x104],
            [0x18, 0x1C, 0x20, 0x120, 0x124],
            [0x0C, 0x10, 0x14, 0x108, 0x10C],
            [0x30, 0x34, 0x38, 0x118, 0x11C],
            [0xF0, 0xF4, 0xF8, 0x110, 0x114],
        ];
        for (bank, want) in Bank::ALL.into_iter().zip(want) {
            let r = bank.regs();
            let got = [r.period, r.mode, r.control, r.cycles, r.count];
            assert_eq!(got, want.map(|o| 0xFFB1_2000 + o), "{bank:?}");
        }
    }

    /// Over the whole debug block and both interfaces' counters, exactly the named words may be read,
    /// and what controls a core never, to read or to write.
    #[test]
    fn nothing_but_the_counters_may_be_touched() {
        let block = 0xFFB1_2000..0xFFB1_3000u64;
        assert_eq!(block.clone().filter(|&a| may_write(a)).count(), 5 * 3 + 1);
        assert_eq!(block.clone().filter(|&a| may_read(a)).count(), 5 * 5 + 4);
        for addr in [
            crate::tensix::SOFT_RESET_0,
            crate::tensix::DISABLE_RESET,
            crate::tensix::TRISC0_RESET_PC,
            crate::tensix::TRISC_RESET_PC_OVERRIDE,
            crate::tensix::CFGREG_RD_CNTL,
            crate::tensix::timestamper::TIMESTAMP,
            crate::tensix::timestamper::CNTL,
        ] {
            assert!(!may_read(addr) && !may_write(addr), "{addr:#x}");
        }
        for noc in 0..2u64 {
            let niu = 0xFFB2_0000 + noc * 0x1_0000;
            let read = (niu..niu + 0x1000).filter(|&a| may_read(a)).count();
            assert_eq!(read, 5 + 16 + 2, "NoC {noc}");
            assert!((niu..niu + 0x1000).all(|a| !may_write(a)));
        }
    }

    #[test]
    fn a_grant_is_the_request_select_with_bit_8() {
        assert_eq!(Counter::L1_UNPACK_A.granted().select, 256);
        assert_eq!(Counter::L1_NOC1_OTHERS[1].granted().select, 263);
        assert_eq!(Counter::L1_NOC1_OTHERS[1].granted().mux, Some(1));
        assert_eq!(Counter::MATH.mode_word(), 0x1_0100);
    }
}
