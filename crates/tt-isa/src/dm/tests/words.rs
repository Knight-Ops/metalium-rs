//! The words of every entry and record header by name: where each field is, that taking an entry apart
//! and putting it together again loses nothing, and that no words make a decoder panic.

extern crate std;

use super::super::record::*;
use super::super::words::*;
use super::super::*;
use super::ALL;
use crate::compact::Compact;
use crate::dataflow::{packet_length, Action, Release, Stream};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use std::{panic, vec, vec::Vec};

/// Of the same cases every run, so that a failure is found again from what it prints.
fn runner(cases: u32) -> TestRunner {
    TestRunner::new_with_rng(
        Config {
            cases,
            failure_persistence: None,
            ..Config::default()
        },
        TestRng::deterministic_rng(RngAlgorithm::ChaCha),
    )
}

/// An entry with something in each word it names, spelled in words, and what makes its words of the
/// fields read from others'.
struct Spelled {
    words: [u32; 8],
    again: fn(&[u32; 8]) -> Option<[u32; 8]>,
}

/// `value`'s words, which are to be `words`, and which `value` is to be read back from.
macro_rules! spelled {
    ($($Struct:ident { $($fields:tt)* } => $words:expr,)*) => {
        vec![$({
            let (value, words) = ($Struct { $($fields)* }, $words);
            assert_eq!(value.encode(), words, "{value:x?}");
            assert_eq!($Struct::of(&words), Some(value));
            let (mut edited, mut other) = (words, [0xffff, 1, 1, 1, 1, 1, 1, 1]);
            assert!($Struct::edit(&mut edited, |fields| assert_eq!(*fields, value)));
            assert!(!$Struct::edit(&mut other, |_| unreachable!()));
            assert_eq!((edited, other), (words, [0xffff, 1, 1, 1, 1, 1, 1, 1]));
            assert_eq!($Struct::of(&[0xffff, 1, 1, 1, 1, 1, 1, 1]), None);
            Spelled { words, again: |w| $Struct::of(w).map($Struct::encode) }
        },)*]
    };
}

/// Every struct of [`super::super::words`] and of the records' headers, against its words as the
/// firmware takes them: the one place that says them apart from the structs.
fn all() -> Vec<Spelled> {
    spelled! {
        Move { op: MoveOp::Read, channel: 1, port: 2, offset: 3, l1: 4, len: 5 }
            => [op::READ, 1, 2, 3, 4, 5, 0, 0],
        Move { op: MoveOp::Write, channel: 1, port: 2, offset: 3, l1: 4, len: 5 }
            => [op::WRITE, 1, 2, 3, 4, 5, 0, 0],
        Move { op: MoveOp::ReadTransposed, channel: 1, port: 2, offset: 3, l1: 4, len: 5 }
            => [op::READ_TRANSPOSED, 1, 2, 3, 4, 5, 0, 0],
        Move { op: MoveOp::ReadBroadcastCol, channel: 1, port: 2, offset: 3, l1: 4, len: 5 }
            => [op::READ_BROADCAST_COL, 1, 2, 3, 4, 5, 0, 0],
        L1Write { x: 1, y: 2, to: 3, from: 4, len: 5 } => [op::WRITE_L1, 1, 2, 3, 4, 5, 0, 0],
        L1Read { x: 1, y: 2, from: 3, to: 4, len: 5 } => [op::READ_L1, 1, 2, 3, 4, 5, 0, 0],
        L1Multicast {
            corners: Corners { start: (1, 2), end: (3, 4) },
            to: 3,
            from: 4,
            len: 5,
            run: 6,
        } => [op::WRITE_L1_MCAST, 0x0403_0201, 0, 3, 4, 5, 6, 0],
        Credit { x: 1, y: 2, addr: 3, value: 4 } => [op::CREDIT, 1, 2, 3, 4, 0, 0, 0],
        WaitCredit { addr: 1, target: 2 } => [op::WAIT_CREDIT, 1, 2, 0, 0, 0, 0, 0],
        L1Copy {
            op: CopyOp::Words,
            src: 1,
            dst: 2,
            count: 3,
            src_stride: 4,
            dst_stride: 5,
            reps: 6,
            steps: RepSteps { src: 7, dst: 8 },
        } => [op::COPY_WORDS, 1, 2, 3, 4, 5, 6, 0x8_0007],
        L1Copy {
            op: CopyOp::Halfwords,
            src: 1,
            dst: 2,
            count: 3,
            src_stride: 4,
            dst_stride: 5,
            reps: 6,
            steps: RepSteps { src: 7, dst: 8 },
        } => [op::COPY_HALFWORDS, 1, 2, 3, 4, 5, 6, 0x8_0007],
        Fill { op: FillOp::Words, value: 1, valid: 2, dst: 3 } => [op::FILL, 1, 2, 3, 0, 0, 0, 0],
        Fill { op: FillOp::Halfwords, value: 1, valid: 2, dst: 3 }
            => [op::FILL_HALFWORDS, 1, 2, 3, 0, 0, 0, 0],
        Pick {
            indices: 1,
            source: 2,
            output: 3,
            bound: 4,
            first: 5,
            rows: 6,
            shape: PickShape::new(4).with_columns(5).with_tiles(6),
        } => [op::INDEX_PICK, 1, 2, 3, 4, 5, 6, 0x6_0504],
        CheckFlags { slot: 1, rows: 2, cols: 3 } => [op::CHECK_FLAGS, 1, 2, 3, 0, 0, 0, 0],
        Buffer { stream: Stream::Transfer, action: Action::Pop, capacity: 4 }
            => [op::CB, 2, 3, 4, 0, 0, 0, 0],
        Released { target: 1, which: Release::Transferred } => [op::RELEASED, 1, 2, 0, 0, 0, 0, 0],
        Pair { reader: 1, writer: 2, capacity: 3, barriers: 4 } => [op::PAIR, 1, 2, 3, 4, 0, 0, 0],
        PairCall {
            read_channel: 1,
            read_offset: 2,
            read_count: 3,
            write_channel: 4,
            write_offset: 5,
            write_count: 6,
            capacity: 7,
        } => [op::PAIR_CALL, 1, 2, 3, 4, 5, 6, 7],
        Kernel { op: KernelOp::Run, generation: 1, programs: [(2, 3), (4, 5), (6, 7)] }
            => [op::KERNEL, 1, 2, 3, 4, 5, 6, 7],
        Kernel { op: KernelOp::Launch, generation: 1, programs: [(2, 3), (4, 5), (6, 7)] }
            => [op::LAUNCH, 1, 2, 3, 4, 5, 6, 7],
        KernelWait { generation: 1 } => [op::KERNEL_WAIT, 1, 0, 0, 0, 0, 0, 0],
        Wait { prefetch: 1 } => [op::WAIT, 1, 0, 0, 0, 0, 0, 0],
        Barrier { target: 1, x: 2, y: 3, wait_only: 4, stands_for: 5, release: 6 }
            => [op::BARRIER, 1, 2, 3, 4, 5, 6, 0],
        Call { channel: 1, offset: 2, count: 3, generation_base: 4, barrier_base: 5 }
            => [op::CALL, 1, 2, 3, 4, 5, 0, 0],
        Poke { address: 1, value: 2 } => [op::POKE, 1, 2, 0, 0, 0, 0, 0],
        SkipIf { at: 1, bound: 2 } => [op::SKIP_IF, 1, 2, 0, 0, 0, 0, 0],
        Loop { reps: 1, body: 2, deltas: 3, gen_step: 4 } => [op::LOOP, 1, 2, 3, 4, 0, 0, 0],
        HostMove { op: HostOp::Read, host_lo: 1, host_hi: 2, l1: 4, len: 5 }
            => [op::HOST_READ, 1, 2, 0, 4, 5, 0, 0],
        HostMove { op: HostOp::Write, host_lo: 1, host_hi: 2, l1: 4, len: 5 }
            => [op::HOST_WRITE, 1, 2, 0, 4, 5, 0, 0],
        Tilize { op: TilizeOp::Tilize, block: 1, stride: 2, slot: 3, valid: 4 }
            => [op::TILIZE, 1, 2, 3, 4, 0, 0, 0],
        Tilize { op: TilizeOp::Untilize, block: 1, stride: 2, slot: 3, valid: 4 }
            => [op::UNTILIZE, 1, 2, 3, 4, 0, 0, 0],
        Gather {
            op: GatherOp::Gather,
            word: GatherWord::new(1),
            a_at: 2,
            b_at: 3,
            i0: 4,
            rows: 5,
            j0: 6,
            cols: 7,
        } => [GATHER, 0x100, 2, 3, 4, 5, 6, 7],
        Gather {
            op: GatherOp::Indexed,
            word: GatherWord::new(1),
            a_at: 2,
            b_at: 3,
            i0: 4,
            rows: 5,
            j0: 6,
            cols: 7,
        } => [GATHER_INDEXED, 0x100, 2, 3, 4, 5, 6, 7],
        Gather {
            op: GatherOp::Host,
            word: GatherWord::new(1),
            a_at: 2,
            b_at: 3,
            i0: 4,
            rows: 5,
            j0: 6,
            cols: 7,
        } => [GATHER_HOST, 0x100, 2, 3, 4, 5, 6, 7],
        Scatter { out_at: 1, stride: 2, i0: 3, rows: 4, j0: 5, cols: 6 }
            => [SCATTER, 1, 2, 3, 4, 5, 6, 0],
        ReadRun { first: 1, count: 2, at: 3, flags: ReadRunFlags::COLUMN_MAJOR, ct: 5, rt: 6 }
            => [READ_RUN, 1, 2, 3, 4, 5, 6, 0],
        WriteRun { first: 1, count: 2, at: 3, ct: 5 } => [WRITE_RUN, 1, 2, 3, 0, 5, 0, 0],
        Pad { op: PadOp::Fill, value: 1, first: 2, count: 3, rows: 4, cols: 5, stage: 6, rt: 7 }
            => [FILL_PAD, 1, 2, 3, 4, 5, 6, 7],
        Pad { op: PadOp::Write, value: 1, first: 2, count: 3, rows: 4, cols: 5, stage: 6, rt: 7 }
            => [PAD_WRITE, 1, 2, 3, 4, 5, 6, 7],
        SelectRows {
            idx_at: 1,
            count: 2,
            bound: 3,
            j0: 4,
            cols: 5,
            stage_at: 6,
            word: SelectRowsWord::dense(7),
        } => [SELECT_ROWS, 1, 2, 3, 4, 5, 6, 0x702],
        ScatterRows {
            idx_at: 1,
            count: 2,
            bound: 3,
            j0: 4,
            cols: 5,
            stage_at: 6,
            word: ScatterRowsWord::default().with_range(1..7),
        } => [SCATTER_ROWS, 1, 2, 3, 4, 5, 6, 0x7_0100],
        PokeRun { address: 1, count: 2 } => [POKE_RUN, 1, 2, 0, 0, 0, 0, 0],
    }
}

/// Every op and record is one of [`all`]'s, but the entry that [`Compact`] spells.
#[test]
fn every_op_has_its_words_named() {
    let named: Vec<u32> = all().iter().map(|e| e.words[0]).collect();
    for o in 0..0x100u32 {
        let probes = [
            [o, 1, 1, 1, 1, 1, 1, 1],
            [o, 1, 1, 1, 0, 0, 0, 0],
            [o, 1, 0, 0, 0, 0, 0, 0],
        ];
        let known = matches!(o, op::PAIR | op::LOOP)
            || record::is_record(o)
            || probes.map(|w| Entry::decode(ALL, w)) != [Err(MoverError::OP); 3];
        assert!(!known || named.contains(&o) || o == op::COMPACT, "{o:#x}");
    }
    let by = [1, 2, 3, 4, 5, 6, 0, 0];
    assert_eq!(IndexedBy::of(&by).encode(), by);
}

/// A word as entries have them: a count or a coordinate, an L1 address, or anything.
fn word() -> impl Strategy<Value = u32> {
    let listed = crate::l1::LISTED.base as u32 / 16..crate::l1::LISTED.end as u32 / 16;
    prop_oneof![
        3 => 0..40u32,
        3 => listed.prop_map(|at| at * 16),
        1 => (0..33u32).prop_map(|bit| 1u32.checked_shl(bit).unwrap_or(0).wrapping_sub(1)),
        1 => any::<u32>(),
    ]
}

/// The words of an entry of any op, or of none.
fn entry() -> impl Strategy<Value = [u32; 8]> {
    (0..0x60u32, proptest::array::uniform7(word()))
        .prop_map(|(o, [a, b, c, d, e, f, g])| [o, a, b, c, d, e, f, g])
}

/// Any words, read by name and written again, are the same words, but for those the entry does not
/// name, which are zero; and reading those gives the same fields.
#[test]
fn an_entry_read_by_name_and_written_again_is_the_same() {
    for Spelled { words, again } in all() {
        let fields = proptest::array::uniform7(prop_oneof![word(), any::<u32>()]);
        let ran = runner(64).run(&fields, |fields| {
            let mut w = words;
            w[1..].copy_from_slice(&fields);
            let kept = core::array::from_fn(|k| if words[k] == 0 { 0 } else { w[k] });
            // A buffer's action and a release's kind are among a few.
            let few = matches!(w[0], op::CB | op::RELEASED);
            prop_assert_eq!(again(&w), (!few || again(&w).is_some()).then_some(kept));
            prop_assert_eq!(again(&kept), again(&w));
            Ok(())
        });
        ran.unwrap_or_else(|e| panic!("{:#x}: {e}", words[0]));
    }
}

/// The words the decoded `entry` came from, by its fields.
fn spelled_again(entry: Entry, w: &[u32; 8]) -> [u32; 8] {
    let xy = |x: u8, y: u8| (u32::from(x), u32::from(y));
    match entry {
        Entry::Move {
            descriptor: d,
            transform,
        } => Move {
            op: match (transform, d.op) {
                (Transform::Transpose, _) => MoveOp::ReadTransposed,
                (Transform::BroadcastCol0, _) => MoveOp::ReadBroadcastCol,
                (Transform::None, op) => MoveOp::of(op).expect("a move's op"),
            },
            channel: u32::from(d.range.channel().index()),
            port: u32::from(d.port),
            offset: d.range.offset() as u32,
            l1: d.l1,
            len: d.range.len() as u32,
        }
        .encode(),
        Entry::L1Write {
            x,
            y,
            to,
            from,
            len,
        } => {
            let (x, y) = xy(x, y);
            L1Write {
                x,
                y,
                to,
                from,
                len,
            }
            .encode()
        }
        Entry::L1Read {
            x,
            y,
            from,
            to,
            len,
        } => {
            let (x, y) = xy(x, y);
            L1Read {
                x,
                y,
                from,
                to,
                len,
            }
            .encode()
        }
        Entry::L1Multicast {
            start,
            end,
            to,
            from,
            len,
            run,
        } => L1Multicast {
            corners: Corners { start, end },
            to,
            from,
            len,
            run: if run { MCAST_RUN_ACKS } else { 0 },
        }
        .encode(),
        Entry::Credit { x, y, addr, value } => {
            let (x, y) = xy(x, y);
            Credit { x, y, addr, value }.encode()
        }
        Entry::WaitCredit { addr, target } => WaitCredit { addr, target }.encode(),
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
        } => L1Copy {
            op: if halfwords {
                CopyOp::Halfwords
            } else {
                CopyOp::Words
            },
            src,
            dst,
            count,
            src_stride,
            dst_stride,
            reps: if reps == 1 { 0 } else { reps },
            steps: RepSteps {
                src: src_rep as u16,
                dst: dst_rep as u16,
            },
        }
        .encode(),
        Entry::Fill {
            value,
            param,
            dst,
            halfwords,
        } => Fill {
            op: if halfwords {
                FillOp::Halfwords
            } else {
                FillOp::Words
            },
            value,
            valid: param,
            dst,
        }
        .encode(),
        Entry::IndexPick(p) => {
            // One column, or one tile, may be left unsaid.
            let said = Pick::of(w).expect("an index pick").shape;
            assert_eq!(
                (said.bytes(), said.columns(), said.tiles()),
                (p.bytes, p.columns, p.tiles)
            );
            Pick {
                indices: p.indices,
                source: p.source,
                output: p.output,
                bound: p.bound,
                first: p.first,
                rows: p.rows,
                shape: said,
            }
            .encode()
        }
        Entry::CheckFlags { slot, rows, cols } => CheckFlags { slot, rows, cols }.encode(),
        Entry::Buffer {
            stream,
            action,
            capacity,
        } => Buffer {
            stream,
            action,
            capacity: u32::from(capacity),
        }
        .encode(),
        Entry::Released { target, which } => Released {
            target: u32::from(target),
            which,
        }
        .encode(),
        Entry::PairCall {
            reader,
            writer,
            capacity,
        } => PairCall {
            read_channel: reader[0],
            read_offset: reader[1],
            read_count: reader[2],
            write_channel: writer[0],
            write_offset: writer[1],
            write_count: writer[2],
            capacity: u32::from(capacity),
        }
        .encode(),
        Entry::Kernel {
            generation,
            programs,
        } => Kernel {
            op: KernelOp::Run,
            generation,
            programs,
        }
        .encode(),
        Entry::Launch {
            generation,
            programs,
        } => Kernel {
            op: KernelOp::Launch,
            generation,
            programs,
        }
        .encode(),
        Entry::KernelWait { generation } => KernelWait { generation }.encode(),
        Entry::Wait { prefetch } => if prefetch {
            Wait::PREFETCH
        } else {
            Wait::MOVES
        }
        .encode(),
        Entry::Barrier {
            target,
            x,
            y,
            arrive,
            release,
        } => {
            let (x, y) = xy(x, y);
            Barrier {
                target,
                x,
                y,
                wait_only: u32::from(!arrive),
                // The profile's, which the mover's entry leaves out.
                stands_for: w[BARRIER_STANDS_FOR],
                release: u32::from(release),
            }
            .encode()
        }
        Entry::Call {
            channel,
            offset,
            count,
            generation_base,
            barrier_base,
        } => Call {
            channel,
            offset,
            count,
            generation_base,
            barrier_base,
        }
        .encode(),
        Entry::Poke { address, value } => Poke { address, value }.encode(),
        Entry::SkipIf { at, bound } => SkipIf { at, bound }.encode(),
        Entry::Compact(c) => c.encode(),
        Entry::Host {
            write,
            host_lo,
            host_hi,
            l1,
            len,
        } => HostMove {
            op: if write { HostOp::Write } else { HostOp::Read },
            host_lo,
            host_hi,
            l1,
            len,
        }
        .encode(),
        Entry::Tilize {
            tilize,
            block,
            stride,
            slot,
            valid,
        } => Tilize {
            op: if tilize {
                TilizeOp::Tilize
            } else {
                TilizeOp::Untilize
            },
            block,
            stride,
            slot,
            valid,
        }
        .encode(),
    }
}

/// Entries the mover runs, one of each op a list may hold.
fn valid() -> Vec<[u32; 8]> {
    let at = crate::l1::DATA.base as u32;
    let program = (crate::l1::PROGRAM_CACHE.base as u32, 4);
    let mv = |op, l1| Move {
        op,
        channel: 3,
        port: 1,
        offset: 64,
        l1,
        len: TILE_SLOT as u32,
    };
    let copy = |op, bytes| L1Copy {
        op,
        src: at,
        dst: at + 4096,
        count: 8,
        src_stride: bytes,
        dst_stride: bytes,
        reps: 16,
        steps: RepSteps { src: 256, dst: 64 },
    };
    let kernel = |op| Kernel {
        op,
        generation: 9,
        programs: [program, (0, 0), program],
    };
    let host = |op| HostMove {
        op,
        host_lo: 64,
        host_hi: 0x1000_0000,
        l1: at,
        len: 64,
    };
    let tilize = |op| Tilize {
        op,
        block: at,
        stride: 256,
        slot: at + 0x4000,
        valid: 0x0504,
    };
    vec![
        mv(MoveOp::Read, at).encode(),
        mv(MoveOp::Write, at).encode(),
        mv(MoveOp::ReadTransposed, at).encode(),
        mv(MoveOp::ReadBroadcastCol, at).encode(),
        L1Write {
            x: 4,
            y: 5,
            to: at,
            from: at + 256,
            len: 64,
        }
        .encode(),
        L1Read {
            x: 5,
            y: 4,
            from: at,
            to: at + 256,
            len: 64,
        }
        .encode(),
        L1Multicast {
            corners: Corners {
                start: (1, 2),
                end: (3, 4),
            },
            to: at,
            from: at + 256,
            len: 64,
            run: MCAST_RUN_ACKS,
        }
        .encode(),
        Credit {
            x: 4,
            y: 5,
            addr: credit_word(1),
            value: 1,
        }
        .encode(),
        WaitCredit {
            addr: credit_word(1),
            target: 3,
        }
        .encode(),
        copy(CopyOp::Words, 4).encode(),
        copy(CopyOp::Halfwords, 2).encode(),
        Fill {
            op: FillOp::Words,
            value: 7,
            valid: 0x0504,
            dst: at,
        }
        .encode(),
        Fill {
            op: FillOp::Halfwords,
            value: 7,
            valid: 0x0504,
            dst: at,
        }
        .encode(),
        Pick {
            indices: at,
            source: at + 0x1040,
            output: at + 0x4100,
            bound: 64,
            first: 32,
            rows: 3,
            shape: PickShape::new(4).with_columns(5).with_tiles(2),
        }
        .encode(),
        CheckFlags {
            slot: at,
            rows: 3,
            cols: 4,
        }
        .encode(),
        Buffer {
            stream: Stream::Output,
            action: Action::Push,
            capacity: 4,
        }
        .encode(),
        Released {
            target: 4,
            which: Release::Packed,
        }
        .encode(),
        PairCall {
            read_channel: 1,
            read_offset: 32,
            read_count: 5,
            write_channel: 2,
            write_offset: 64,
            write_count: 6,
            capacity: 7,
        }
        .encode(),
        kernel(KernelOp::Run).encode(),
        kernel(KernelOp::Launch).encode(),
        KernelWait { generation: 9 }.encode(),
        Wait::PREFETCH.encode(),
        Barrier {
            target: 3,
            x: 1,
            y: 2,
            wait_only: 1,
            stands_for: 2,
            release: 1,
        }
        .encode(),
        Call {
            channel: 1,
            offset: 32,
            count: 3,
            generation_base: 4,
            barrier_base: 5,
        }
        .encode(),
        SkipIf { at, bound: 3 }.encode(),
        host(HostOp::Read).encode(),
        host(HostOp::Write).encode(),
        tilize(TilizeOp::Tilize).encode(),
        tilize(TilizeOp::Untilize).encode(),
        Compact {
            flags: at,
            keys: 0,
            ids: at + 0x4000,
            count: 100,
            first: 0,
            keep: 64,
            fill: 5,
        }
        .encode(),
    ]
}

/// What the mover runs is what its words say, field by field: an entry it takes, its fields put in
/// their words again, is that entry. From entries it runs with two words moved, and from any words.
#[test]
fn a_decoded_entry_has_the_fields_of_its_words() {
    let valid = valid();
    let mut ops = Vec::new();
    for w in &valid {
        assert!(
            Entry::decode(ALL, *w).is_ok(),
            "{w:x?}: {:?}",
            Entry::decode(ALL, *w)
        );
        ops.push(w[0]);
    }
    let moved = (
        0..valid.len(),
        proptest::array::uniform2((0..8usize, word())),
    );
    let moved = moved.prop_map(|(k, moves)| {
        let mut w = valid[k];
        moves.iter().for_each(|&(at, word)| w[at] = word);
        w
    });
    let ran = runner(10_000).run(&prop_oneof![moved, entry()], |w| {
        if let Ok(e) = Entry::decode(ALL, w) {
            let again = spelled_again(e, &w);
            // A move's last two words and a wait's last six are no refusal's, and nothing's.
            let end = match e {
                Entry::Move { .. } => 6,
                Entry::Wait { .. } => 2,
                _ => 8,
            };
            prop_assert_eq!(&again[..end], &w[..end], "{:x?}", e);
        }
        Ok(())
    });
    ran.unwrap_or_else(|e| panic!("{e}"));
}

/// No list makes a decoder panic, whatever its words: an entry, a loop's block, a packet's header, a
/// tensor's reference and an indexed gather's.
#[test]
fn no_words_make_a_decoder_panic() {
    let list = proptest::collection::vec(entry(), 1..12);
    let ran = runner(5_000).run(&(any::<u32>(), word(), list), |(usable, index, list)| {
        let w = list[0];
        let _ = Entry::decode(usable, w);
        let _ = Entry::decode_l1(w);
        let _ = Compact::decode(w);
        let _ = packet_length(w);
        assert!(entry_span(w) >= 1);
        if let Some(loops) =
            Loop::of(&w).or_else(|| Loop::of(&[op::LOOP, w[1], w[2], w[3], w[4], 0, 0, 0]))
        {
            let mut block = list.clone();
            block[0] = loops.encode();
            if let Ok(block) = LoopBlock::decode(&block) {
                assert!(block.span() <= list.len());
            }
        }
        if let [a, b, ..] = list[..] {
            if let Ok(t) = TensorRef::decode([a, b]) {
                // The reader's marks are not the tensor's.
                prop_assert_eq!(TensorRef::decode(t.encode()), Ok(t));
            }
        }
        if let Some(rec) = list.first_chunk::<6>() {
            let mut rec = *rec;
            rec[0][0] = GATHER_INDEXED;
            let _ = indexed_gather(&rec, &mut |_| index);
        }
        Ok(())
    });
    ran.unwrap_or_else(|e| panic!("{e}"));
}
