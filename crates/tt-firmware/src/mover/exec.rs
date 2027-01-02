//! One list entry, whatever its op.

use super::barrier::{barrier, ARRIVE, SPLIT, SPLIT_BUILT, WHOLE};
use super::barrier_stamps::{barrier_done, barrier_met};
use super::list::DEAD;
use super::op_kinds::OP_KINDS_LEN;
use super::prefetch::{prefetch_cap, pump, pump_finish, PUMP_TURN};
use super::reads::{host_move, read_l1, read_l1_at};
use super::replay::{pair_call, CALL_BASE};
use super::roles::{await_roles, kernel, launch};
use super::stamps::{wait_begin, wait_end, STAMPS};
use super::tiles::{
    broadcast_col0_from_scratch, copy_words, fill, tile_layout, transpose_from_scratch,
};
use super::totals::{land, nc_clock, nc_waited, since_now, spent, spent_at, TOTALS, TOTALS_BUILT};
use super::writes::{credit, issue, issue_l1_write, multicast_l1, run};
use super::{rd, reader_only, wr, IS_NC, PREFETCH_TXN, TXN};
use crate::M;
use tt_firmware::{noc, publish};
use tt_isa::dataflow::{Action, Endpoint};
use tt_isa::dm::{self, op, Descriptor, Entry, MoverError, Transform};

/// Whether `op` is one of the other mover's alone. Constant lists, not `Mover::permits`: with them
/// the compiler drops every branch of `Entry::decode` this mover never runs (it is inlined in
/// [`exec`]), and an op that is no op at all is left for `decode` to call `MoverError::OP`.
const fn refused(op: u32) -> bool {
    if IS_NC {
        matches!(
            op,
            op::READ
                | op::READ_TRANSPOSED
                | op::READ_BROADCAST_COL
                | op::READ_L1
                | op::COPY_WORDS
                | op::COPY_HALFWORDS
                | op::INDEX_PICK
                | op::RELEASED
                | op::PAIR_CALL
                | op::LIST
                | op::KERNEL_WAIT
                | op::KERNEL
                | op::LAUNCH
                | op::BARRIER
                | op::CALL
                | op::POKE
                | op::SKIP_IF
                | op::HOST_READ
                | op::HOST_WRITE
                | op::TILIZE
                | op::UNTILIZE
                | op::FILL
                | op::FILL_HALFWORDS
                | op::LOOP
        )
    } else {
        matches!(
            op,
            op::WRITE | op::WRITE_L1 | op::WRITE_L1_MCAST | op::CHECK_FLAGS | op::COMPACT
        )
    }
}
const _: () = {
    let mut op = 0;
    while op <= OP_KINDS_LEN {
        assert!(!(refused(op) && M.permits(op)), "refused and permitted");
        op += 1;
    }
};

/// Run one list entry: plain entries are issued without waiting; a transposed
/// read waits for its own tile before rearranging it; a kernel or a wait entry
/// first waits for everything before it. The ops' handlers are inlined, so that all of it is one
/// function in the hot section.
#[link_section = ".text.hot"]
pub(super) fn exec(me: (u8, u8), usable: u32, w: [u32; 8]) -> Result<(), MoverError> {
    if refused(w[0]) {
        return Err(MoverError::DIRECTION);
    }
    // B's peer read skips the general decode, as a GDDR read skips `exec` ([`read_l1`]).
    if !IS_NC && w[0] == op::READ_L1 {
        return read_l1(me, &w);
    }
    match Entry::decode(usable, w)? {
        Entry::IndexPick(pick) => {
            reader_only()?;
            index_pick(pick)?;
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
            reader_only()?;
            land();
            publish();
            let since = since_now();
            copy_words(
                src, dst, count, src_stride, dst_stride, reps, src_rep, dst_rep, halfwords,
            );
            publish();
            spent(dm::b_totals::What::Copy, since);
            if TOTALS_BUILT {
                TOTALS.add(dm::b_totals::What::Words as usize, reps * count);
            }
        }
        Entry::Buffer {
            stream,
            action,
            capacity,
        } => buffer(stream, action, capacity)?,
        Entry::Released { target, which } => {
            reader_only()?;
            let since = since_now();
            tt_firmware::dataflow::released(target, which)?;
            // The slot's next user waits for the compute cores, or for NC.
            let packed = matches!(which, tt_isa::dataflow::Release::Packed);
            spent_at(
                dm::b_totals::What::Written as usize + usize::from(packed),
                since,
            );
        }
        Entry::PairCall {
            reader,
            writer,
            capacity,
        } => {
            reader_only()?;
            let generation_base = CALL_BASE.get();
            pair_call(me, usable, reader, writer, capacity, generation_base)?;
        }
        Entry::Move {
            descriptor,
            transform: transform @ (Transform::Transpose | Transform::BroadcastCol0),
        } => {
            reader_only()?;
            read_rearranged(me, descriptor, transform)?;
        }
        Entry::Move { descriptor, .. } => issue(me, descriptor)?,
        Entry::L1Write {
            x,
            y,
            to,
            from,
            len,
        } => {
            if !IS_NC {
                return Err(MoverError::DIRECTION);
            }
            let since = nc_clock();
            issue_l1_write(me, (x, y), to, from, len)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Credit { x, y, addr, value } => credit(me, (x, y), addr, value)?,
        Entry::WaitCredit { addr, target } => wait_credit(addr, target)?,
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => {
            reader_only()?;
            read_l1_at(me, (x, y), from, to, len)?;
        }
        Entry::L1Multicast {
            start,
            end,
            to,
            from,
            len,
            run,
            tell,
        } => {
            if !IS_NC {
                return Err(MoverError::DIRECTION);
            }
            let since = nc_clock();
            multicast_l1(me, start, end, [to, from, len], run, tell)?;
            nc_waited(tt_isa::dataflow::NcWait::Issue, since);
        }
        Entry::Kernel {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed.
            noc::wait(TXN);
            publish();
            kernel(generation, programs)?;
        }
        Entry::Wait { prefetch } => wait(prefetch)?,
        Entry::Barrier {
            target,
            x,
            y,
            arrive,
            release,
        } => {
            reader_only()?;
            if STAMPS && !IS_NC {
                barrier_met(&w);
            }
            // Everything this unit moved before it has landed.
            noc::wait(TXN);
            publish();
            // SAFETY: one core, no interrupts.
            let phase = if SPLIT_BUILT && SPLIT.get() {
                ARRIVE
            } else {
                WHOLE
            };
            barrier(me, target, x, y, arrive, release, phase)?;
            if STAMPS && !IS_NC {
                barrier_done(&w);
            }
        }
        Entry::Poke { address, value } => {
            reader_only()?;
            // The roles read the word only once a later `KERNEL` posts their
            // generation.
            wr(u64::from(address), value);
            publish();
        }
        Entry::SkipIf { at, bound } => {
            reader_only()?;
            // The word landed before its batch's `CB` push, an earlier batch's: nothing to wait for.
            let dead = tt_isa::dataflow::dead(rd(u64::from(at)), bound);
            DEAD.set(dead);
        }
        Entry::CheckFlags { slot, rows, cols } => {
            if !IS_NC {
                return Err(MoverError::DIRECTION);
            }
            check_flags(slot, rows, cols)?;
        }
        Entry::Compact(c) => {
            if !IS_NC {
                return Err(MoverError::DIRECTION);
            }
            // As `CHECK_FLAGS`: the packed flags are visible first, and the slid datums before
            // the writes that follow read them.
            publish();
            c.run(|at| rd(u64::from(at)), |at, v| wr(u64::from(at), v))?;
            publish();
        }
        // Only as a list of its own, which `run_list_at` runs (B's).
        Entry::Call { .. } => {
            reader_only()?;
            return Err(IS_CALL);
        }
        Entry::Launch {
            generation,
            programs,
        } => {
            reader_only()?;
            // The operands it computes on must have landed, and anything
            // still being written out of the slots it computes into.
            noc::wait(TXN);
            publish();
            launch(generation, programs);
        }
        Entry::KernelWait { generation } => {
            reader_only()?;
            await_roles(generation)?;
        }
        Entry::Host {
            write,
            host_lo,
            host_hi,
            l1,
            len,
        } => {
            reader_only()?;
            host_move(me, write, host_lo, host_hi, l1, len);
        }
        Entry::Tilize {
            tilize,
            block,
            stride,
            slot,
            valid,
        } => {
            reader_only()?;
            // The side it reads may still be arriving.
            land();
            publish();
            let since = since_now();
            tile_layout(
                tilize,
                u64::from(block),
                stride as usize,
                u64::from(slot),
                valid,
            );
            // Visible in L1 before anything else reads it.
            publish();
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
        Entry::Fill {
            value,
            param,
            dst,
            halfwords,
        } => {
            reader_only()?;
            // The tile it fills may still be arriving.
            land();
            publish();
            let since = since_now();
            fill(value, param, u64::from(dst), halfwords);
            spent_at(dm::b_totals::What::Loops as usize, since);
        }
    }
    Ok(())
}

/// [`op::INDEX_PICK`]: datums of the source's tiles, each at the index the index tile holds for it.
#[inline(always)]
fn index_pick(pick: dm::IndexPick) -> Result<(), MoverError> {
    let dm::IndexPick {
        indices,
        source,
        output,
        bound,
        first,
        rows,
        bytes,
        columns,
        tiles,
    } = pick;
    land();
    publish();
    let since = since_now();
    // Validate every logical index before copying any datum. Padding
    // indices are never read, and an index past the source performs no access.
    for c in 0..columns {
        for r in 0..rows {
            let at = dm::face_index(r as usize, c as usize) as u64;
            let index = rd(u64::from(indices) + dm::TILE_DATA + at * 4);
            if index >= bound {
                return Err(MoverError::DOMAIN);
            }
        }
    }
    let slot = if bytes == 2 {
        dm::BF16_TILE_SLOT
    } else {
        dm::TILE_SLOT
    };
    for c in 0..columns {
        for r in 0..rows {
            let dst = dm::face_index(r as usize, c as usize) as u64;
            let index = rd(u64::from(indices) + dm::TILE_DATA + dst * 4);
            if index < first || index - first >= 32 * tiles {
                continue;
            }
            let (t, j) = ((index - first) / 32, (index - first) % 32);
            let src = dm::face_index(r as usize, j as usize) as u64;
            let from =
                u64::from(source) + u64::from(t) * slot + dm::TILE_DATA + src * u64::from(bytes);
            let to = u64::from(output) + dm::TILE_DATA + dst * u64::from(bytes);
            // SAFETY: decode bounds/alignment cover whole slots (the source's `tiles`
            // of them); r, c < 32 and the checked tile-relative column < 32 bound both
            // face indices.
            unsafe {
                if bytes == 2 {
                    core::ptr::write_volatile(
                        to as *mut u16,
                        core::ptr::read_volatile(from as *const u16),
                    );
                } else {
                    core::ptr::write_volatile(
                        to as *mut u32,
                        core::ptr::read_volatile(from as *const u32),
                    );
                }
            }
        }
    }
    publish();
    spent_at(dm::b_totals::What::Loops as usize, since);
    Ok(())
}

/// [`op::CB`]: a circular buffer's counters moved, or waited for.
#[inline(always)]
fn buffer(
    stream: tt_isa::dataflow::Stream,
    action: Action,
    capacity: u16,
) -> Result<(), MoverError> {
    let (endpoint, actor) = if M == dm::Mover::B {
        (Endpoint::Reader, 0)
    } else {
        (Endpoint::Writer, 4)
    };
    if matches!(action, Action::Push | Action::Pop) {
        let since = nc_clock();
        noc::wait(TXN);
        nc_waited(tt_isa::dataflow::NcWait::Drain, since);
        publish();
    }
    let since = nc_clock();
    tt_firmware::dataflow::buffer(stream, action, capacity, endpoint, actor)?;
    if action == Action::Wait {
        nc_waited(tt_isa::dataflow::NcWait::Credits, since);
    }
    Ok(())
}

/// A read whose tile is rearranged on its way into its slot, by way of the scratch.
#[inline(always)]
fn read_rearranged(
    me: (u8, u8),
    descriptor: Descriptor,
    transform: Transform,
) -> Result<(), MoverError> {
    // Everything before it has landed, and the scratch is free.
    land();
    let since = since_now();
    run(
        me,
        Descriptor {
            l1: M.scratch as u32,
            ..descriptor
        },
    )?;
    publish();
    if transform == Transform::Transpose {
        transpose_from_scratch(u64::from(descriptor.l1));
    } else {
        broadcast_col0_from_scratch(u64::from(descriptor.l1));
    }
    // Visible in L1 before anything else reads the slot.
    publish();
    spent_at(dm::b_totals::What::Rearrange as usize, since);
    Ok(())
}

/// [`op::WAIT_CREDIT`].
#[inline(always)]
fn wait_credit(addr: u32, target: u32) -> Result<(), MoverError> {
    let since = nc_clock();
    let began = since_now();
    // B issues its queued prefetch while it waits, as at a barrier (`pump` is nothing on NC).
    tt_firmware::dataflow::credit_with(u64::from(addr), target, if IS_NC { 4 } else { 0 }, || {
        pump(PUMP_TURN);
    })?;
    nc_waited(tt_isa::dataflow::NcWait::Credits, since);
    spent_at(dm::b_totals::What::Credits as usize, began);
    Ok(())
}

/// [`op::WAIT`]: everything before it has landed, the reads that went ahead too with `prefetch`.
#[inline(always)]
fn wait(prefetch: bool) -> Result<(), MoverError> {
    land();
    // NC issues no prefetch, and the reads in flight on the ID are B's ([`finish_prefetch`]).
    if prefetch && !IS_NC {
        let stamped = wait_begin(dm::trace_mode::PREFETCH_WAIT);
        // The job's kernel waits for these reads now, and no small op is left to make room
        // for: what is left goes out at B's own read cap where that is higher, then at the
        // prefetch's cap again.
        noc::set_cap_in_flight(PREFETCH_TXN, noc::cap(TXN).max(prefetch_cap()));
        let pumped = pump_finish();
        noc::wait(PREFETCH_TXN);
        noc::set_cap(PREFETCH_TXN, prefetch_cap());
        pumped?;
        wait_end(stamped);
    }
    publish();
    Ok(())
}

/// [`op::CHECK_FLAGS`]: a status tile's flags are all 1.
#[inline(always)]
fn check_flags(slot: u32, rows: u32, cols: u32) -> Result<(), MoverError> {
    // The packet's ready credit follows pack retirement. Fence the
    // SFPU-generated status tile before validating it; no tensor
    // arithmetic or host intermediate download is involved.
    publish();
    for r in 0..rows {
        for c in 0..cols {
            let index = dm::face_index(r as usize, c as usize);
            if rd(u64::from(slot) + dm::TILE_DATA + index as u64 * 4) != 1 {
                return Err(MoverError::DOMAIN);
            }
        }
    }
    Ok(())
}

/// What [`exec`] returns for a valid `CALL`, which only [`super::list::run_list_at`] runs:
/// no `dm::error` code.
pub(super) const IS_CALL: MoverError = MoverError::from_word(u32::MAX);
