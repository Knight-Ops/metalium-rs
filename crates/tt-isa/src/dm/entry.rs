//! A list entry decoded and checked, on the host and on the mover alike.

use super::words::{
    Barrier, Buffer, Call, CheckFlags, Corners, Credit, Fill, HostMove, HostOp, Kernel, KernelWait,
    L1Copy, L1Multicast, L1Write, Move, PairCall, Pick, Poke, Released, SkipIf, Tilize, TilizeOp,
    WaitCredit,
};
use super::*;

/// What the mover does to a tile it reads before anything else sees it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Transform {
    /// Nothing: the bytes land where the descriptor says.
    None,
    /// [`op::READ_TRANSPOSED`].
    Transpose,
    /// [`op::READ_BROADCAST_COL`].
    BroadcastCol0,
}

/// The fields of an [`op::INDEX_PICK`], checked.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IndexPick {
    pub indices: u32,
    pub source: u32,
    pub output: u32,
    pub bound: u32,
    pub first: u32,
    pub rows: u32,
    pub bytes: u32,
    /// Index columns, each picking into the output's same column (1..=32).
    pub columns: u32,
    /// The source's consecutive tiles (1..=32).
    pub tiles: u32,
}

/// A decoded list entry: a move ([`Descriptor`], possibly a transposed tile
/// read), work on tiles in L1, or a step of the list's control.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Entry {
    /// [`op::SKIP_IF`]: the word at `at` read against `bound`.
    SkipIf { at: u32, bound: u32 },
    /// [`op::INDEX_PICK`].
    IndexPick(IndexPick),
    CopyWords {
        src: u32,
        dst: u32,
        count: u32,
        src_stride: u32,
        dst_stride: u32,
        /// Times the `count` copies run (1 for a plain copy), each from `src_rep` and
        /// `dst_rep` bytes past the one before.
        reps: u32,
        src_rep: u32,
        dst_rep: u32,
        halfwords: bool,
    },
    Released {
        target: u16,
        which: crate::dataflow::Release,
    },
    Buffer {
        stream: crate::dataflow::Stream,
        action: crate::dataflow::Action,
        capacity: u16,
    },
    PairCall {
        reader: [u32; 3],
        writer: [u32; 3],
        capacity: u16,
    },
    Move {
        descriptor: Descriptor,
        transform: Transform,
    },
    /// [`op::WRITE_L1_MCAST`]: [`Entry::L1Write`] to every tile of `start..=end`.
    L1Multicast {
        start: (u8, u8),
        end: (u8, u8),
        to: u32,
        from: u32,
        len: u32,
        /// Its acknowledgements left to the next entry ([`MCAST_RUN_ACKS`]).
        run: bool,
        /// The credit word of this tile raised by one and set on those once the bytes have landed, if any.
        tell: Option<core::num::NonZeroU32>,
    },
    /// [`op::WRITE_L1`]: `len` bytes of this tile's L1 at `from` to `to` in the L1 of `(x, y)`.
    L1Write {
        x: u8,
        y: u8,
        to: u32,
        from: u32,
        len: u32,
    },
    /// [`op::CREDIT`]: add `value` to the word at `addr` in the L1 of `(x, y)`.
    Credit { x: u8, y: u8, addr: u32, value: u32 },
    /// [`op::WAIT_CREDIT`]: wait until the word at `addr` in this tile's L1 reaches `target`.
    WaitCredit { addr: u32, target: u32 },
    /// [`op::READ_L1`]: `len` bytes at `from` in the L1 of `(x, y)` to `to` in this tile's.
    L1Read {
        x: u8,
        y: u8,
        from: u32,
        to: u32,
        len: u32,
    },
    /// [`op::FILL`].
    Fill {
        value: u32,
        /// The valid region ([`fill::param`]).
        param: u32,
        dst: u32,
        halfwords: bool,
    },
    /// [`op::KERNEL`]: point each role at its program, if named, post
    /// `generation`, and wait for it.
    Kernel {
        generation: u32,
        /// Per role, `(address, words)` of a resident program, or `(0, 0)`.
        programs: [(u32, u32); 3],
    },
    /// [`op::WAIT`]; `prefetch`, whether it also drains [`TXN_PREFETCH`].
    Wait { prefetch: bool },
    /// [`op::BARRIER`]: `arrive` false is its wait-only form; `release`, word 6.
    Barrier {
        target: u32,
        x: u8,
        y: u8,
        arrive: bool,
        release: bool,
    },
    /// [`op::CALL`]: run `count` entries from GDDR.
    Call {
        channel: u32,
        offset: u32,
        count: u32,
        generation_base: u32,
        barrier_base: u32,
    },
    /// [`op::POKE`]: one role-mailbox word.
    Poke { address: u32, value: u32 },
    /// Device-generated domain flags, checked by the writer before scatter.
    CheckFlags { slot: u32, rows: u32, cols: u32 },
    /// [`op::COMPACT`].
    Compact(crate::compact::Compact),
    /// [`op::LAUNCH`]: [`Entry::Kernel`] without the wait.
    Launch {
        generation: u32,
        programs: [(u32, u32); 3],
    },
    /// [`op::KERNEL_WAIT`]: the wait.
    KernelWait { generation: u32 },
    /// [`op::HOST_READ`] and [`op::HOST_WRITE`]. The address in two words, not
    /// a `u64`: a `u64` would raise every `Entry`'s alignment to 8.
    Host {
        write: bool,
        host_lo: u32,
        host_hi: u32,
        l1: u32,
        len: u32,
    },
    /// [`op::TILIZE`] (`tilize`) and [`op::UNTILIZE`]: `block` is the
    /// row-major side, `slot` the tile's datums.
    Tilize {
        tilize: bool,
        block: u32,
        stride: u32,
        slot: u32,
        valid: u32,
    },
}

impl Entry {
    /// [`Entry::decode`] of an [`op::READ_L1`] or [`op::WRITE_L1`] (`w[0]` is one of them): what the
    /// mover's own `READ_L1` path runs before its request, so the two refuse alike.
    #[inline(always)]
    pub fn decode_l1(w: [u32; 8]) -> Result<Self, MoverError> {
        // An `L1Read`'s are the same five: its remote address, `from`, third and its local one, `to`,
        // fourth.
        let (x, y, to, from, len) = (
            L1Write::x(&w),
            L1Write::y(&w),
            L1Write::to(&w),
            L1Write::from(&w),
            L1Write::len(&w),
        );
        if len == 0 || len > crate::noc::niu::MAX_REQUEST_BYTES || w[6] != 0 || w[7] != 0 {
            return Err(MoverError::LENGTH);
        }
        if w[0] == op::WRITE_L1
            && x <= 0x3f
            && y <= 0x3f
            && crate::noc::grid::is_ethernet_translated(x as u8, y as u8)
        {
            // Into an Ethernet tile's ring TX slots only
            // (`crate::eth::tensix_may_write`); only NC on NoC #1 sends it.
            if from % 16 != to % 16
                || !crate::l1::LISTED.contains(u64::from(from), u64::from(len))
                || !crate::eth::tensix_may_write(u64::from(to), u64::from(len))
            {
                return Err(MoverError::ALIGNMENT);
            }
            return Ok(Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            });
        }
        if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
            return Err(MoverError::RANGE);
        }
        if from % 16 != to % 16
            || !crate::l1::LISTED.contains(u64::from(from), u64::from(len))
            || !crate::l1::LISTED.contains(u64::from(to), u64::from(len))
        {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(if w[0] == op::READ_L1 {
            Entry::L1Read {
                x: x as u8,
                y: y as u8,
                from: to,
                to: from,
                len,
            }
        } else {
            Entry::L1Write {
                x: x as u8,
                y: y as u8,
                to,
                from,
                len,
            }
        })
    }

    /// Decode entry words against the `usable` mask.
    ///
    /// Each operation's own checks are in a function of its own, inlined: the movers hold one
    /// copy of this, in the loop that runs a list.
    #[inline(always)]
    pub fn decode(usable: u32, w: [u32; 8]) -> Result<Self, MoverError> {
        match w[0] {
            // The hot path first: a plain read or write is most of every list
            // (`silicon_perf::mover_read_shapes` times it per entry).
            op::READ | op::WRITE => {
                // [`Move`]'s words, by place: by name the mover's code for them is laid out anew.
                Descriptor::decode(usable, w[0], w[1], w[2], w[3], w[4], w[5]).map(|descriptor| {
                    Entry::Move {
                        descriptor,
                        transform: Transform::None,
                    }
                })
            }
            op::CHECK_FLAGS => Self::decode_check_flags(w),
            op::COPY_WORDS | op::COPY_HALFWORDS => Self::decode_copy_words(w),
            op::WRITE_L1_MCAST => Self::decode_l1_multicast(w),
            op::CREDIT => Self::decode_credit(w),
            op::WAIT_CREDIT => Self::decode_wait_credit(w),
            op::INDEX_PICK => Self::decode_index_pick(w),
            op::RELEASED => Self::decode_released(w),
            op::CB => Self::decode_buffer(w),
            op::PAIR_CALL => Self::decode_pair_call(usable, w),
            op::READ_TRANSPOSED | op::READ_BROADCAST_COL => {
                Self::decode_transforming_read(usable, w)
            }
            op::KERNEL_WAIT => Self::decode_kernel_wait(w),
            op::KERNEL | op::LAUNCH => Self::decode_kernel(w),
            op::BARRIER => Self::decode_barrier(w),
            op::CALL => Self::decode_call(usable, w),
            op::POKE => Self::decode_poke(w),
            op::SKIP_IF => Self::decode_skip_if(w),
            op::HOST_READ | op::HOST_WRITE => Self::decode_host(w),
            op::TILIZE | op::UNTILIZE => Self::decode_tilize(w),
            op::FILL | op::FILL_HALFWORDS => Self::decode_fill(w),
            op::WRITE_L1 | op::READ_L1 => Self::decode_l1(w),
            op::COMPACT => crate::compact::Compact::decode(w).map(Entry::Compact),
            op::WAIT => match w[1] {
                0 => Ok(Entry::Wait { prefetch: false }),
                WAIT_PREFETCH => Ok(Entry::Wait { prefetch: true }),
                _ => Err(MoverError::RANGE),
            },
            _ => Err(MoverError::OP),
        }
    }

    /// [`op::CHECK_FLAGS`].
    #[inline(always)]
    fn decode_check_flags(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(CheckFlags { slot, rows, cols }) = CheckFlags::of(&w) else {
            return Err(MoverError::OP);
        };
        if !(1..=32).contains(&rows) || !(1..=32).contains(&cols) || w[4..].iter().any(|&v| v != 0)
        {
            return Err(MoverError::OP);
        }
        if slot % 16 != 0
            || u64::from(slot) < crate::l1::LISTED.base
            || u64::from(slot) + TILE_SLOT > crate::l1::LISTED.end
        {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::CheckFlags { slot, rows, cols })
    }

    /// [`op::COPY_WORDS`] or [`op::COPY_HALFWORDS`].
    #[inline(always)]
    fn decode_copy_words(w: [u32; 8]) -> Result<Self, MoverError> {
        let reps = match L1Copy::reps(&w) {
            0 if w[7] == 0 => 1,
            0 => return Err(MoverError::OP),
            2..=op::COPY_REPS_MAX => L1Copy::reps(&w),
            _ => return Err(MoverError::LENGTH),
        };
        if L1Copy::count(&w) == 0 || L1Copy::count(&w) > 1024 {
            return Err(MoverError::LENGTH);
        }
        let (src_rep, dst_rep) = (
            u32::from(L1Copy::steps(&w).src),
            u32::from(L1Copy::steps(&w).dst),
        );
        let width = if w[0] == op::COPY_HALFWORDS { 2 } else { 4 };
        for (at, stride, step) in [
            (L1Copy::src(&w), L1Copy::src_stride(&w), src_rep),
            (L1Copy::dst(&w), L1Copy::dst_stride(&w), dst_rep),
        ] {
            let end = u64::from(at)
                .checked_add(u64::from(reps - 1) * u64::from(step))
                .and_then(|v| v.checked_add(u64::from(L1Copy::count(&w) - 1) * u64::from(stride)))
                .and_then(|v| v.checked_add(u64::from(width)));
            let Some(end) = end else {
                return Err(MoverError::ALIGNMENT);
            };
            if (at | stride | step) % width != 0
                || u64::from(at) < crate::l1::LISTED.base
                || end > crate::l1::LISTED.end
            {
                return Err(MoverError::ALIGNMENT);
            }
        }
        Ok(Self::CopyWords {
            src: L1Copy::src(&w),
            dst: L1Copy::dst(&w),
            count: L1Copy::count(&w),
            src_stride: L1Copy::src_stride(&w),
            dst_stride: L1Copy::dst_stride(&w),
            reps,
            src_rep,
            dst_rep,
            halfwords: width == 2,
        })
    }

    /// [`op::WRITE_L1_MCAST`].
    #[inline(always)]
    fn decode_l1_multicast(w: [u32; 8]) -> Result<Self, MoverError> {
        let (to, from, len) = (
            L1Multicast::to(&w),
            L1Multicast::from(&w),
            L1Multicast::len(&w),
        );
        let Corners {
            start: (x0, y0),
            end: (x1, y1),
        } = L1Multicast::corners(&w);
        if len == 0
            || len > MCAST_LEN_MAX
            || L1Multicast::run(&w) & !MCAST_RUN_ACKS != 0
            || w[7] != 0
        {
            return Err(MoverError::LENGTH);
        }
        if x0 > x1 || y0 > y1 {
            return Err(MoverError::RANGE);
        }
        let mut x = x0;
        while x <= x1 {
            // Rows are a range, so the two corner rows bound every tile's.
            if !crate::noc::grid::is_tensix_geometry(x, y0)
                || !crate::noc::grid::is_tensix_geometry(x, y1)
            {
                return Err(MoverError::RANGE);
            }
            x += 1;
        }
        // Or one op-level credit word's 16 bytes to another's ([`CREDITS`]): a sender's count
        // set in its readers' ready words (`tt_kernels::tile_op::multicast`).
        let credit = |a: u32| {
            u64::from(a) >= CREDITS
                && u64::from(a) + 16 <= CREDITS_END
                && (u64::from(a) - CREDITS) % 16 == 0
        };
        let listed = crate::l1::LISTED.contains(u64::from(from), u64::from(len))
            && crate::l1::LISTED.contains(u64::from(to), u64::from(len));
        let tell = L1Multicast::tell(&w);
        if from % 16 != to % 16
            || !(listed || (len == 16 && credit(from) && credit(to)))
            || !(tell == 0 || credit(tell))
        {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::L1Multicast {
            start: (x0, y0),
            end: (x1, y1),
            to,
            from,
            len,
            run: L1Multicast::run(&w) == MCAST_RUN_ACKS,
            tell: core::num::NonZeroU32::new(tell),
        })
    }

    /// [`op::CREDIT`].
    #[inline(always)]
    fn decode_credit(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(Credit { x, y, addr, value }) = Credit::of(&w) else {
            return Err(MoverError::OP);
        };
        if w[5..].iter().any(|&word| word != 0) {
            return Err(MoverError::OP);
        }
        if value == 0 {
            return Err(MoverError::LENGTH);
        }
        if x <= 0x3f && y <= 0x3f && crate::noc::grid::is_ethernet_translated(x as u8, y as u8) {
            // An Ethernet tile's ring doorbell, its one creditable word
            // (`crate::eth::tensix_may_credit`); only NC on NoC #1 sends it.
            if !crate::eth::tensix_may_credit(u64::from(addr)) {
                return Err(MoverError::ALIGNMENT);
            }
            return Ok(Entry::Credit {
                x: x as u8,
                y: y as u8,
                addr,
                value,
            });
        }
        if x > 0x3f || y > 0x3f || !crate::noc::grid::is_tensix_geometry(x as u8, y as u8) {
            return Err(MoverError::RANGE);
        }
        if !credit_addr(addr) {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::Credit {
            x: x as u8,
            y: y as u8,
            addr,
            value,
        })
    }

    /// [`op::WAIT_CREDIT`].
    #[inline(always)]
    fn decode_wait_credit(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(WaitCredit { addr, target }) = WaitCredit::of(&w) else {
            return Err(MoverError::OP);
        };
        if w[3..].iter().any(|&word| word != 0) {
            return Err(MoverError::OP);
        }
        if !credit_addr(addr) {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::WaitCredit { addr, target })
    }

    /// [`op::INDEX_PICK`].
    #[inline(always)]
    fn decode_index_pick(w: [u32; 8]) -> Result<Self, MoverError> {
        let (bytes, columns, tiles) = (
            Pick::shape(&w).bytes(),
            Pick::shape(&w).columns(),
            Pick::shape(&w).tiles(),
        );
        if Pick::bound(&w) == 0
            || Pick::bound(&w) > i32::MAX as u32
            || Pick::first(&w) >= Pick::bound(&w)
            || Pick::first(&w) % 32 != 0
            || Pick::rows(&w) == 0
            || Pick::rows(&w) > 32
            || !matches!(bytes, 2 | 4)
            || columns > 32
            || tiles > 32
            || Pick::shape(&w).bits() >> 24 != 0
        {
            return Err(MoverError::LENGTH);
        }
        let slot = if bytes == 2 {
            BF16_TILE_SLOT
        } else {
            TILE_SLOT
        };
        for (at, len) in [
            (Pick::indices(&w), TILE_SLOT),
            (Pick::source(&w), slot * u64::from(tiles)),
            (Pick::output(&w), slot),
        ] {
            if at % 64 != 0
                || u64::from(at) < crate::l1::LISTED.base
                || u64::from(at) + len > crate::l1::LISTED.end
            {
                return Err(MoverError::ALIGNMENT);
            }
        }
        Ok(Self::IndexPick(IndexPick {
            indices: Pick::indices(&w),
            source: Pick::source(&w),
            output: Pick::output(&w),
            bound: Pick::bound(&w),
            first: Pick::first(&w),
            rows: Pick::rows(&w),
            bytes,
            columns,
            tiles,
        }))
    }

    /// [`op::RELEASED`].
    #[inline(always)]
    fn decode_released(w: [u32; 8]) -> Result<Self, MoverError> {
        let Released { target, which } = Released::of(&w).ok_or(MoverError::OP)?;
        if target > u32::from(u16::MAX) || w[3..].iter().any(|&word| word != 0) {
            return Err(MoverError::OP);
        }
        Ok(Entry::Released {
            target: target as u16,
            which,
        })
    }

    /// [`op::CB`].
    #[inline(always)]
    fn decode_buffer(w: [u32; 8]) -> Result<Self, MoverError> {
        let action = Buffer::action(&w).ok_or(MoverError::OP)?;
        let stream = Buffer::stream(&w).ok_or(MoverError::OP)?;
        if Buffer::capacity(&w) == 0
            || Buffer::capacity(&w) >= 0x8000
            || w[4..].iter().any(|&word| word != 0)
        {
            return Err(MoverError::OP);
        }
        Ok(Entry::Buffer {
            stream,
            action,
            capacity: Buffer::capacity(&w) as u16,
        })
    }

    /// [`op::PAIR_CALL`].
    #[inline(always)]
    fn decode_pair_call(usable: u32, w: [u32; 8]) -> Result<Self, MoverError> {
        if PairCall::capacity(&w) == 0 || PairCall::capacity(&w) >= 0x8000 {
            return Err(MoverError::OP);
        }
        for stream in PairCall::sections(&w) {
            let stream_end = u64::from(stream[1]) + u64::from(stream[2]) * ENTRY_BYTES;
            if stream[0] >= u32::from(crate::dram::CHANNELS)
                || usable & (1 << stream[0]) == 0
                || stream[1] % ENTRY_BYTES as u32 != 0
                || stream[2] == 0
                || stream_end > crate::dram::CHANNEL_BYTES
            {
                return Err(MoverError::RANGE);
            }
        }
        Ok(Entry::PairCall {
            reader: [
                PairCall::read_channel(&w),
                PairCall::read_offset(&w),
                PairCall::read_count(&w),
            ],
            writer: [
                PairCall::write_channel(&w),
                PairCall::write_offset(&w),
                PairCall::write_count(&w),
            ],
            capacity: PairCall::capacity(&w) as u16,
        })
    }

    /// [`op::READ_TRANSPOSED`] or [`op::READ_BROADCAST_COL`]: exactly one slot, into a 16-aligned
    /// L1 slot inside L1.
    #[inline(always)]
    fn decode_transforming_read(usable: u32, w: [u32; 8]) -> Result<Self, MoverError> {
        if u64::from(Move::len(&w)) != TILE_SLOT || Move::l1(&w) % 16 != 0 {
            return Err(MoverError::LENGTH);
        }
        // The NoC half lands in the scratch slot, 64-aligned; check it so.
        let d = Descriptor::decode(
            usable,
            op::READ,
            Move::channel(&w),
            Move::port(&w),
            Move::offset(&w),
            SCRATCH as u32,
            Move::len(&w),
        )?;
        if u64::from(Move::l1(&w)) + TILE_SLOT > crate::tensix::L1_SIZE {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::Move {
            descriptor: Descriptor {
                l1: Move::l1(&w),
                ..d
            },
            transform: if w[0] == op::READ_TRANSPOSED {
                Transform::Transpose
            } else {
                Transform::BroadcastCol0
            },
        })
    }

    /// [`op::KERNEL_WAIT`].
    #[inline(always)]
    fn decode_kernel_wait(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(KernelWait { generation }) = KernelWait::of(&w) else {
            return Err(MoverError::OP);
        };
        if generation == 0 || w[2..].iter().any(|&v| v != 0) {
            return Err(if generation == 0 {
                MoverError::GENERATION
            } else {
                MoverError::OP
            });
        }
        Ok(Entry::KernelWait { generation })
    }

    /// [`op::KERNEL`] or [`op::LAUNCH`].
    #[inline(always)]
    fn decode_kernel(w: [u32; 8]) -> Result<Self, MoverError> {
        // Zero is what a resident runner reads as "not resident".
        if Kernel::generation(&w) == 0 {
            return Err(MoverError::GENERATION);
        }
        let cache = crate::l1::PROGRAM_CACHE;
        let mut programs = [(0, 0); 3];
        for (t, p) in programs.iter_mut().enumerate() {
            let (at, len) = Kernel::program(&w, t);
            if at == 0 && len == 0 {
                continue;
            }
            // The length word may carry `mailbox::loops::LOOPED` (a loop
            // header leads the program), which the runner reads; the
            // bounds are the words'.
            let words = len & crate::dataflow::LENGTH_MASK;
            let bytes = u64::from(words) * 4;
            if at % 16 != 0
                || words > crate::mailbox::PROGRAM_MAX
                || !cache.contains(u64::from(at), bytes)
            {
                return Err(MoverError::PROGRAM);
            }
            *p = (at, len);
        }
        Ok(if w[0] == op::LAUNCH {
            Entry::Launch {
                generation: Kernel::generation(&w),
                programs,
            }
        } else {
            Entry::Kernel {
                generation: Kernel::generation(&w),
                programs,
            }
        })
    }

    /// [`op::BARRIER`].
    #[inline(always)]
    fn decode_barrier(w: [u32; 8]) -> Result<Self, MoverError> {
        // Word 5, a wait's barriers ([`BARRIER_STANDS_FOR`]): zero on an arrival.
        if Barrier::x(&w) > 0x3f
            || Barrier::y(&w) > 0x3f
            || Barrier::wait_only(&w) > 1
            || (Barrier::wait_only(&w) == 0 && Barrier::stands_for(&w) != 0)
            || Barrier::stands_for(&w) > 0xffff
            || Barrier::release(&w) > 1
            || w[7] != 0
        {
            return Err(MoverError::OP);
        }
        Ok(Entry::Barrier {
            target: Barrier::target(&w),
            x: Barrier::x(&w) as u8,
            y: Barrier::y(&w) as u8,
            arrive: Barrier::wait_only(&w) == 0,
            release: Barrier::release(&w) == 1,
        })
    }

    /// [`op::CALL`].
    #[inline(always)]
    fn decode_call(usable: u32, w: [u32; 8]) -> Result<Self, MoverError> {
        // Entries are 32 bytes, read 32-byte aligned; a channel's offset
        // fits the word (`crate::dram`).
        if Call::count(&w) == 0
            || Call::offset(&w) % ENTRY_BYTES as u32 != 0
            || w[6] != 0
            || w[7] != 0
        {
            return Err(MoverError::OP);
        }
        if Call::channel(&w) >= u32::from(crate::dram::CHANNELS)
            || usable & (1 << Call::channel(&w)) == 0
        {
            return Err(MoverError::RANGE);
        }
        Ok(Entry::Call {
            channel: Call::channel(&w),
            offset: Call::offset(&w),
            count: Call::count(&w),
            generation_base: Call::generation_base(&w),
            barrier_base: Call::barrier_base(&w),
        })
    }

    /// [`op::POKE`].
    #[inline(always)]
    fn decode_poke(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(Poke { address, value }) = Poke::of(&w) else {
            return Err(MoverError::OP);
        };
        if !is_role_mailbox_word(address) || w[3..].iter().any(|&v| v != 0) {
            return Err(MoverError::OP);
        }
        Ok(Entry::Poke { address, value })
    }

    /// [`op::SKIP_IF`].
    #[inline(always)]
    fn decode_skip_if(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(SkipIf { at, bound }) = SkipIf::of(&w) else {
            return Err(MoverError::OP);
        };
        if w[3..].iter().any(|&v| v != 0) {
            return Err(MoverError::OP);
        }
        if at % 4 != 0 || !crate::l1::LISTED.contains(u64::from(at), 4) {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::SkipIf { at, bound })
    }

    /// [`op::HOST_READ`] or [`op::HOST_WRITE`].
    #[inline(always)]
    fn decode_host(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(HostMove {
            op,
            host_lo,
            host_hi,
            l1,
            len,
        }) = HostMove::of(&w)
        else {
            return Err(MoverError::OP);
        };
        let host = u64::from(host_hi) << 32 | u64::from(host_lo);
        if w[3] != 0 || w[6] != 0 || w[7] != 0 || !host_window(host) {
            return Err(MoverError::OP);
        }
        if len == 0 {
            return Err(MoverError::LENGTH);
        }
        let in_l1 = (u64::from(l1) + u64::from(len)) <= crate::tensix::L1_SIZE;
        let one_word = u64::from(host_lo) + u64::from(len) <= 1 << 32;
        if host % crate::dram::ALIGN != u64::from(l1) % crate::dram::ALIGN || !in_l1 || !one_word {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::Host {
            write: op == HostOp::Write,
            host_lo,
            host_hi,
            l1,
            len,
        })
    }

    /// [`op::TILIZE`] or [`op::UNTILIZE`].
    #[inline(always)]
    fn decode_tilize(w: [u32; 8]) -> Result<Self, MoverError> {
        let Some(Tilize {
            op,
            block,
            stride,
            slot,
            valid,
        }) = Tilize::of(&w)
        else {
            return Err(MoverError::OP);
        };
        if valid & !0x1f1f != 0 || w[5..].iter().any(|&v| v != 0) {
            return Err(MoverError::OP);
        }
        let l1 = crate::tensix::L1_SIZE;
        // What it touches of the block: its valid rows' valid columns.
        let (rows, cols) = (
            u64::from(fill::extent(valid & 0xff)),
            u64::from(fill::extent(valid >> 8)),
        );
        let block_end = u64::from(block) + (rows - 1) * u64::from(stride) + 4 * cols;
        if block % 4 != 0
            || stride % 4 != 0
            || u64::from(stride) < 4 * cols
            || slot % 16 != 0
            || block_end > l1
            || u64::from(slot) + 4096 > l1
        {
            return Err(MoverError::ALIGNMENT);
        }
        Ok(Entry::Tilize {
            tilize: op == TilizeOp::Tilize,
            block,
            stride,
            slot,
            valid,
        })
    }

    /// [`op::FILL`] or [`op::FILL_HALFWORDS`].
    #[inline(always)]
    fn decode_fill(w: [u32; 8]) -> Result<Self, MoverError> {
        if w[0] == op::FILL_HALFWORDS && Fill::value(&w) > u32::from(u16::MAX) {
            return Err(MoverError::OP);
        }
        let bytes = if w[0] == op::FILL_HALFWORDS {
            BF16_TILE_SLOT
        } else {
            TILE_SLOT
        };
        let slot = |at: u32| at % 16 == 0 && u64::from(at) + bytes <= crate::tensix::L1_SIZE;
        if !slot(Fill::dst(&w)) {
            return Err(MoverError::ALIGNMENT);
        }
        // Only the region's bits, and nothing past them: a valid-row
        // count past 32 would walk past the tile.
        if Fill::valid(&w) & !0x1f1f != 0 || w[4..].iter().any(|&v| v != 0) {
            return Err(MoverError::OP);
        }
        Ok(Entry::Fill {
            value: Fill::value(&w),
            param: Fill::valid(&w),
            dst: Fill::dst(&w),
            halfwords: w[0] == op::FILL_HALFWORDS,
        })
    }
}
