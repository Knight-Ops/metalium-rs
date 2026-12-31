//! A [`GATHER`]'s operands laid, or taken into L1, by column: the reads that are not a plain walk of rows.

use super::*;

#[cfg(test)]
mod tests;

/// A [`GATHER`]'s `B` laid by column ([`TensorRef::col_tiles`]) and taken into L1 by column
/// ([`RefMarks::L1_BY_COLUMN`]; `docs/guide/storage-formats.md`): run `r` is column
/// `ch + r` (`ch` the first column), on that column's channel of `B`'s reference, from its base
/// there plus `(column / n) * stride` (`stride` a column's bytes) and `off` (the record's first
/// row), into `l1 + r * bytes`. Each run is read in pieces of
/// [`crate::noc::niu::MAX_REQUEST_BYTES`] ([`BSpan::piece`]; one request each, so the in-flight caps
/// count what they did), the port rotating as a tile's would: the same bytes into the same slots
/// as a read a tile, in a few large reads (X10). A read ahead ([`GatherFlags::PREFETCH`]) too, under its
/// own cap. It rides in every read ahead ([`PrefetchCursor`]), so it is kept small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BSpan {
    ch: u32,
    /// GDDR offset and L1 address of the first run's first byte.
    off: u64,
    l1: u32,
    /// Runs, each `bytes` long; GDDR advances `stride` from one run to the next, L1 `bytes`.
    runs: u32,
    bytes: u32,
    stride: u64,
    /// Pieces a run, and each piece's bytes (the last of a run may be shorter).
    pieces: u32,
    piece: u32,
}

impl BSpan {
    /// The piece of a record: one request, for a stream and a read ahead alike.
    /// (A read ahead a slot a piece was measured too: its small ops were faster, its products
    /// slower by more.)
    fn piece() -> u32 {
        crate::noc::niu::MAX_REQUEST_BYTES
    }

    /// The span of a `B` laid by column ([`TensorRef::col_tiles`]) that its reader takes into L1
    /// by column ([`RefMarks::L1_BY_COLUMN`]): column `j0 + j`'s rows `kt` long, one run each, at
    /// `b_at + j * kt * slot`. Refuses a block that leaves its grid's row or its columns' length,
    /// or whose last byte on any channel is past what an offset names.
    #[cold]
    #[inline(never)]
    fn of_columns(
        b: &TensorRef,
        b_at: u32,
        kt: u32,
        j0: u32,
        cols: u32,
        slot: u32,
        piece: u32,
    ) -> Result<Self, MoverError> {
        if b.n == 0 || b.col_tiles == 0 || piece == 0 {
            return Err(MoverError::LAYOUT);
        }
        let (r0, c0) = (b.first / b.ct, b.first % b.ct + j0);
        let ends = |a: u32, n: u32| a.checked_add(n).ok_or(MoverError::RANGE);
        if ends(c0, cols)? > b.ct || ends(r0, kt)? > b.col_tiles {
            return Err(MoverError::RANGE);
        }
        let bytes = kt.checked_mul(slot).ok_or(MoverError::RANGE)?;
        let (n, slot64) = (u32::from(b.n), u64::from(slot));
        let col_bytes = u64::from(b.col_tiles) * slot64;
        // Each channel's furthest byte is in its last column of the block.
        for k in 0..cols.min(n) {
            let c = c0 + cols - 1 - k;
            let end = u64::from(b.base[(c % n) as usize])
                + u64::from(c / n) * col_bytes
                + u64::from(r0) * slot64
                + u64::from(bytes);
            if end > u64::from(u32::MAX) + 1 {
                return Err(MoverError::RANGE);
            }
        }
        Ok(BSpan {
            ch: c0,
            off: u64::from(r0) * slot64,
            l1: b_at,
            runs: cols,
            bytes,
            stride: col_bytes,
            pieces: bytes.div_ceil(piece),
            piece,
        })
    }

    /// Reads in all.
    pub(super) fn count(&self) -> u32 {
        self.runs * self.pieces
    }

    /// Read `n` of [`BSpan::count`], of `B` (`b`, its reference), by column: the runs' pieces in turn (piece 0 of each column, then piece 1,
    /// ...). A unit's columns sit on consecutive channels, and units whose runs start on the same
    /// channel would otherwise all read it at once (a two-channel hotspot at four columns a run,
    /// `docs/guide/matmul.md`). The same bytes to the same slots, in
    /// another order. Out of line, as [`walk_by_column`] is.
    #[cold]
    #[inline(never)]
    pub(super) fn read_by_column(&self, b: &TensorRef, n: u32) -> [u32; 8] {
        let (run, piece) = (n % self.runs, n / self.runs);
        let at = piece * self.piece;
        let (c, nb) = (self.ch + run, u32::from(b.n));
        let k = (c % nb) as usize;
        let column = u64::from(b.base[k]) + u64::from(c / nb) * self.stride;
        Move {
            op: MoveOp::Read,
            channel: u32::from(b.channels[k]),
            port: n % PORTS,
            offset: (column + self.off + u64::from(at)) as u32,
            l1: self.l1 + run * self.bytes + at,
            len: (self.bytes - at).min(self.piece),
        }
        .encode()
    }
}

/// A [`GATHER`]'s `B` span, by its reference's marks: by column ([`BSpan::of_columns`]) where its
/// reader asks for that order, else none (a tile at a time, or resident: a resident `B`'s mark names
/// the order its slots hold). Refuses an order its `B` cannot take, a mark beside a layout it does
/// not describe, and a read ahead ([`GatherFlags::PREFETCH`]) of a `B` laid by column but read a tile
/// at a time: [`PrefetchCursor`] walks only interleaved tiles, so that its per-read code is the
/// interleaved code alone (the host reads such a record in place, `tile_op::ahead::split`).
// All but the slot are words of `rec`, which its callers have read: read here again, they lay the
// movers' expansion, which is hot, out anew.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub(super) fn gather_span(
    rec: &[[u32; 8]],
    b: &TensorRef,
    word: GatherWord,
    b_at: u32,
    kt: u32,
    j0: u32,
    cols: u32,
    slot: u32,
) -> Result<Option<BSpan>, MoverError> {
    let (b_t, b_resident) = (
        word.contains(GatherFlags::B_TRANSPOSED),
        word.contains(GatherFlags::B_RESIDENT),
    );
    if l1_by_column(rec, 1) || (b.col_tiles != 0 && laid_for_reader(rec, 3)) {
        return Err(MoverError::LAYOUT);
    }
    if l1_by_column(rec, 3) {
        if b.col_tiles == 0 || b_t {
            return Err(MoverError::LAYOUT);
        }
        // Resident, the mark names the order its slots already hold: nothing is read.
        if b_resident {
            return Ok(None);
        }
        let piece = BSpan::piece();
        return BSpan::of_columns(b, b_at, kt, j0, cols, slot, piece).map(Some);
    }
    if b.col_tiles != 0 && word.contains(GatherFlags::PREFETCH) {
        return Err(MoverError::LAYOUT);
    }
    Ok(None)
}

/// One operand of a [`GATHER`] with an operand laid by column, read a tile at a time as the
/// interleaved walk reads it. Laid by column ([`TensorRef::col_tiles`]), tile `(r, col)`, by tile
/// number as [`TensorRef::tile`] counts, is on channel `col % n` at slot `(col / n) * col_tiles +
/// r`; interleaved, where [`TensorRef::tile`] puts it (the other operand's walk): `outer`
/// rows of `inner` tiles, tile `(o, k)` op(X)'s `(r0 + o, c0 + k)` (`A`: `r0` is `i0`; `B`: `c0`
/// is `j0`), into `at + (o * inner + k) * slot` on port `(r0 + c0 + o + k) % PORTS`. Transposed,
/// it is `(c0 + k, r0 + o)` as it lies, moved by `transposed`'s op, whole; untransposed, the last
/// row's first `thin` rows alone where asked (an FP32 or BF16 `A`). A walk stays in its row
/// (or, transposed, its column).
struct ColumnWalk {
    r0: u32,
    c0: u32,
    outer: u32,
    inner: u32,
    at: u32,
    slot: u32,
    /// Its reads' op when it is read transposed. A `MoveOp` here lays the walk's code out anew.
    transposed: Option<u32>,
    thin: u32,
}

/// [`ColumnWalk`]'s reads of `x`, in a record [`gather_by_column`] took out of line, as every
/// by-column path is: [`TensorRef::tile`], [`Cursor`] and the [`GATHER`] arm stay the interleaved
/// code alone. The mover's per-tile loops are hot for every op, and a by-column branch in them, or
/// by-column code between their blocks, made every model 2-3% slower with no tensor laid by
/// column (`docs/learnings/silicon-operating-notes.md`). `emit` is a trait object, so the
/// mover's issue code is not copied in (the B image's room is `dm::IMAGE_MAX`). Each walk's first
/// tile takes one division; each next one a step (an interleaved operand down a column, which no
/// layout's product reads, [`TensorRef::tile_in`] each).
#[cold]
#[inline(never)]
fn walk_by_column(
    x: &TensorRef,
    w: &ColumnWalk,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), MoverError>,
) -> Result<(), MoverError> {
    let (n, by_column) = (u32::from(x.n), x.col_tiles != 0);
    if n == 0 {
        return Err(MoverError::RANGE);
    }
    let down = w.transposed.is_some();
    // An operand's own slot, read whole: down a column too, where only an FP32 one or a BF16 `B`
    // the kernel transposes ([`GatherFlags::B_UNPACK_TRANSPOSE`]) goes.
    let slot = w.slot;
    // A tile's slot is `(g * per + r) * slot` on channel `c`: by column, `g` its column group,
    // `per` a column's tiles and `r` its row; interleaved, `g` its slot (`per` 1, `r` 0). Each
    // next tile is a step, the channel carrying into `g`: down a column by column, a row; along
    // a row, a channel; interleaved down a column, `ct` tiles. One loop body for every walk (the
    // B image's room).
    let (dr, dc, dg) = match (by_column, down) {
        (true, true) => (1, 0, 0),
        (false, true) => (0, x.ct % n, x.ct / n),
        (_, false) => (0, 1, 0),
    };
    let per = if by_column { x.col_tiles } else { 1 };
    for o in 0..w.outer {
        let (i, j) = if down {
            (w.c0, w.r0 + o)
        } else {
            (w.r0 + o, w.c0)
        };
        let t = x.first + i * x.ct + j;
        let (mut r, mut c, mut g) = if by_column {
            let (r, col) = (t / x.ct, t % x.ct);
            let (rows, cols) = if down { (w.inner, 1) } else { (1, w.inner) };
            let past = |a: u32, k: u32, end: u32| a.checked_add(k).is_none_or(|e| e > end);
            if past(r, rows, x.col_tiles) || past(col, cols, x.ct) {
                return Err(MoverError::RANGE);
            }
            (r, col % n, col / n)
        } else {
            (0, t % n, t / n)
        };
        // Each read: whole tiles, or (the last row of an `A`, where asked) face 0 whole and face
        // 1's first `thin` rows, as the interleaved walk reads.
        let thin = if o + 1 == w.outer && !down { w.thin } else { 0 };
        let (op, data, bytes) = match (w.transposed, thin) {
            (Some(op), _) => (op, 0, w.slot),
            (None, 0) => (op::READ, 0, w.slot),
            (None, thin) => (op::READ, SLOT_DATA, thin_bytes(w.slot, thin)),
        };
        for k in 0..w.inner {
            // `c < n <= 8` (`TensorRef::decode`), so the mask only spares a bounds check.
            let at = c as usize & 7;
            let off = (g.checked_mul(per))
                .and_then(|s| s.checked_add(r)?.checked_mul(slot))
                .and_then(|o| o.checked_add(x.base[at]))
                .ok_or(MoverError::RANGE)?;
            let port = (w.r0 + w.c0 + o + k) % PORTS;
            let to = w.at + (o * w.inner + k) * w.slot;
            emit([
                op,
                u32::from(x.channels[at]),
                port,
                off + data,
                to + data,
                bytes,
                0,
                0,
            ])?;
            (r, c, g) = (r + dr, c + dc, g + dg);
            if c >= n {
                (c, g) = (c - n, g + 1);
            }
        }
    }
    Ok(())
}

/// A [`GATHER`] with an operand laid by column, or a mark of the L1 order (refused unless `B` is
/// laid by column and read by column), out of line: `B`'s marks checked before anything is read
/// ([`gather_span`]), then `A`'s reads and `B`'s, each operand in its own layout
/// ([`walk_by_column`]), or `B`'s span. The same reads the arm gives an interleaved record, at
/// each tile's place.
#[cold]
#[inline(never)]
pub(super) fn gather_by_column(
    rec: &[[u32; 8]],
    a: &TensorRef,
    b: &TensorRef,
    [a_slot, b_slot]: [u32; 2],
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), MoverError>,
) -> Result<(), MoverError> {
    // The header and the slots as its arm checked them.
    let h = &rec[0];
    let (word, a_at, b_at) = (Gather::word(h), Gather::a_at(h), Gather::b_at(h));
    let (i0, rows, j0, cols) = (
        Gather::i0(h),
        Gather::rows(h),
        Gather::j0(h),
        Gather::cols(h),
    );
    let a_t = word.contains(GatherFlags::A_TRANSPOSED);
    let b_t = word.contains(GatherFlags::B_TRANSPOSED);
    let kt = word.kt();
    let span = gather_span(rec, b, word, b_at, kt, j0, cols, b_slot)?;
    if !word.contains(GatherFlags::A_RESIDENT) {
        let walk = ColumnWalk {
            r0: i0,
            c0: 0,
            outer: rows,
            inner: kt,
            at: a_at,
            slot: a_slot,
            transposed: a_t.then_some(op::READ_TRANSPOSED),
            thin: word.rows(),
        };
        walk_by_column(a, &walk, emit)?;
    }
    if let Some(span) = span {
        for n in 0..span.count() {
            emit(span.read_by_column(b, n))?;
        }
        return Ok(());
    }
    if word.contains(GatherFlags::B_RESIDENT) {
        return Ok(());
    }
    // Unpacked, the kernel transposes the tile as it lies.
    let op = match word.contains(GatherFlags::B_UNPACK_TRANSPOSE) {
        true => op::READ,
        false => op::READ_TRANSPOSED,
    };
    let walk = ColumnWalk {
        r0: 0,
        c0: j0,
        outer: kt,
        inner: cols,
        at: b_at,
        slot: b_slot,
        transposed: b_t.then_some(op),
        thin: 0,
    };
    walk_by_column(b, &walk, emit)
}

/// A [`GATHER`]'s `B` span ([`gather_span`]) read beside an `A` its arm read in line, each piece
/// one request, by column. Out of line, so the arm's own code is the interleaved code with one
/// test between its loops.
#[cold]
#[inline(never)]
pub(super) fn gather_span_reads(
    span: &BSpan,
    b: &TensorRef,
    emit: &mut dyn FnMut([u32; 8]) -> Result<(), MoverError>,
) -> Result<(), MoverError> {
    (0..span.count()).try_for_each(|n| emit(span.read_by_column(b, n)))
}
