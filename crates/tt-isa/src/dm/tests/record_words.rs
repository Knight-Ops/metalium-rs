//! A record of any words is expanded or refused by the host ([`record::expand`]): it never panics, and
//! what it refuses for a sum past a word the movers' expansions could not have run.

extern crate std;

use super::super::record::{self, *};
use super::super::*;
use super::words::runner;
use super::ALL;
use proptest::prelude::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::{panic, vec, vec::Vec};

/// Entries enough for a record of a few tiles a side: a longer expansion stops here, as one stops at
/// the first entry its mover refuses.
const ENTRIES: usize = 4096;

/// Words of a record: mostly a small count or an address with room above it, else one near the end of
/// what a word holds, or anything.
fn word() -> BoxedStrategy<u32> {
    let word = prop_oneof![
        12 => 1..5u32,
        4 => 0..34u32,
        2 => (0..0x1_8000u32).prop_map(|at| at * 16),
        2 => (0..0x3000u32).prop_map(|k| u32::MAX - k),
        1 => (0..33u32).prop_map(|bit| 1u32.checked_shl(bit).unwrap_or(0).wrapping_sub(1)),
        1 => any::<u32>(),
    ];
    // Many go into a record: each alone on the heap, not all of them on the test's stack.
    word.boxed()
}

/// A tensor's two entries: mostly ones [`TensorRef::decode`] takes, of a few columns.
fn tensor() -> impl Strategy<Value = [[u32; 8]; 2]> {
    let slot = prop_oneof![Just(0), Just(BF16_TILE_SLOT as u32)];
    let marks = prop_oneof![4 => Just(0), 1 => 0..8u32];
    let base = proptest::array::uniform8(prop_oneof![
        6 => (0..0x1000u32).prop_map(|at| at * 64),
        1 => word(),
    ]);
    let head = (
        0..9u32,
        any::<u32>(),
        word(),
        0..40u32,
        marks,
        0..9u32,
        slot,
    );
    (head, base).prop_map(|((n, channels, first, ct, marks, col_tiles, slot), base)| {
        [[n, channels, first, ct, marks, col_tiles, slot, 0], base]
    })
}

/// A word of flags and fields, which most bits set at random would have refused.
fn flags() -> impl Strategy<Value = u32> {
    let gather = (1..5u32, 0..8u32, 0..17u32, 0..5u32, 0..5u32, any::<u32>()).prop_map(
        |(kt, low, rows, a, b, high)| {
            let rows = if high & 0x300 == 0 { rows } else { 0 };
            let (a, b) = if high & 0xc00 == 0 { (a, b) } else { (0, 0) };
            low | rows << 3 | kt << 8 | a << 22 | high & high >> 1 & 0xf << 25 | b << 29
        },
    );
    let rows = (0..8u32, 0..5u32, 0..32u32).prop_map(|(low, log, at)| {
        let field = if low & 4 != 0 { log << 24 } else { at << 8 };
        low | field
    });
    prop_oneof![4 => gather, 2 => rows, 2 => 0..0x60u32, 1 => word()]
}

/// A record of any op, its words where they matter to it mostly in reach of its expansion.
fn any_record() -> impl Strategy<Value = Vec<[u32; 8]>> {
    let ops = [
        GATHER,
        SCATTER,
        FILL_PAD,
        READ_RUN,
        WRITE_RUN,
        PAD_WRITE,
        SELECT_ROWS,
        SCATTER_ROWS,
        POKE_RUN,
        GATHER_INDEXED,
    ];
    let head = proptest::array::uniform7(word());
    let rest = (tensor(), tensor(), proptest::array::uniform8(word()));
    (0..ops.len(), head, flags(), rest).prop_map(move |(k, mut h, flags, (x, y, by))| {
        let op = ops[k];
        match op {
            GATHER | GATHER_INDEXED => h[0] = flags,
            READ_RUN => h[3] = flags,
            SELECT_ROWS | SCATTER_ROWS => h[6] = flags,
            _ => {}
        }
        let [a, b, c, d, e, f, g] = h;
        let mut rec = vec![[op, a, b, c, d, e, f, g], x[0], x[1], y[0], y[1], by];
        if matches!(op, GATHER | GATHER_INDEXED) && rec[1][1] % 4 != 0 {
            // References that leave the slots to the header's formats.
            (rec[1][6], rec[3][6]) = (0, 0);
        }
        if op == GATHER_INDEXED {
            // Of a small block, by rows or columns, with the two words that must be zero.
            rec[0][1] &= !(GatherFlags::B_RESIDENT | GatherFlags::PREFETCH).bits();
            let [_, r, block, bound, mode, ..] = rec[5];
            (rec[5][1], rec[5][4]) = (r % 33, mode & 1);
            (rec[5][2], rec[5][3]) = (9 + block % 41, 1 + bound % 41);
            (rec[5][6], rec[5][7]) = (0, 0);
        }
        rec.truncate(record::len(op));
        rec
    })
}

/// Every record expands or is refused, whatever its words, and each op's reach their loops.
#[test]
fn no_words_make_the_host_expansion_panic() {
    let taken = RefCell::new(HashMap::new());
    let ran = runner(10_000).run(&any_record(), |rec| {
        let mut left = ENTRIES;
        let whole = record::expand(&rec, |_| {
            left -= 1;
            if left == 0 {
                return Err(MoverError::LENGTH);
            }
            Ok(())
        });
        if whole.is_ok() {
            *taken.borrow_mut().entry(rec[0][0]).or_insert(0u32) += 1;
        }
        Ok(())
    });
    ran.unwrap_or_else(|e| panic!("{e}"));
    let taken = taken.into_inner();
    for op in (0..0x100).filter(|&op| record::is_record(op)) {
        assert!(taken.contains_key(&op), "{op:#x}: {taken:?}");
    }
}

/// What the host refuses for its sums, a mover refuses too, or could only have run on a sum that
/// wrapped: the check takes nothing away from tensors that lie in their channels.
#[test]
fn a_record_refused_for_its_sums_is_no_movers() {
    let refused = Cell::new(0);
    let ran = runner(10_000).run(&any_record(), |mut rec| {
        for x in (2..rec.len()).step_by(2) {
            rec[x].iter_mut().for_each(|base| *base %= 1 << 20);
        }
        // An index tile that passes the end is refused whole, whichever of its words are read.
        match rec[0][0] {
            SELECT_ROWS | SCATTER_ROWS => rec[0][1] %= 1 << 20,
            GATHER_INDEXED => rec[5][0] %= 1 << 20,
            _ => {}
        }
        if rec[0][0] == SCATTER_ROWS {
            // All its rows: a range past `count` writes none, wherever they are.
            rec[0][7] &= !0x3f_3f00;
        }
        if record::expand(&rec, |_| Err(MoverError::OP)) != Err(MoverError::RANGE) {
            return Ok(());
        }
        // The furthest row an index may name.
        let last = match rec[0][0] {
            SELECT_ROWS | SCATTER_ROWS => rec[0][3].wrapping_sub(1),
            _ => 0,
        };
        let entry = |w| Entry::decode(ALL, w).map(|_| ());
        let ran = panic::catch_unwind(|| match record::direction(rec[0][0]) {
            Some(Direction::Write) => record::expand_writes(&rec, |_| last, entry),
            _ => record::expand_reads(&rec, |_| last, entry),
        });
        prop_assert!(!matches!(ran, Ok(Ok(()))), "{rec:x?}");
        refused.set(refused.get() + 1);
        Ok(())
    });
    ran.unwrap_or_else(|e| panic!("{e}"));
    assert!(refused.get() > 100, "{}", refused.get());
}
