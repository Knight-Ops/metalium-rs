//! Whether a record's own arithmetic stays within its 32-bit words, whatever words it holds.
//!
//! The expansion is the movers' hot code and adds without checking: a tile's number, its offset past
//! its slot's header, a slot's address in L1. Every entry it makes is checked where it is decoded, but
//! a sum that wrapped would be checked as the address it wrapped to. So the host checks the sums here,
//! once a record, before it sends one ([`expand()`]), and the movers' images hold none of this.

use super::*;

/// Refuse `rec` ([`MoverError::RANGE`]) if a sum of its expansion would pass what a word holds: of
/// every row a [`SELECT_ROWS`] or [`SCATTER_ROWS`] index may name, of a [`GATHER`]'s operands it
/// reads. What the expansion refuses before it adds (an extent of none or too many, a tensor that does
/// not decode, a word with an unknown bit) passes here, for the expansion to refuse in its own words.
pub(super) fn check(rec: &[[u32; 8]]) -> Result<(), MoverError> {
    let Some(h) = rec.first().filter(|h| rec.len() == len(h[0])) else {
        return Err(MoverError::OP);
    };
    match h[0] {
        GATHER => {
            let word = Gather::word(h);
            let (rows, cols, kt) = (
                Span(Gather::i0(h), Gather::rows(h)),
                Span(Gather::j0(h), Gather::cols(h)),
                Span(0, word.kt()),
            );
            let read =
                |x, resident, slot: Result<u64, MoverError>, l1, [i, j]: [Span; 2], turned| {
                    let (Ok(slot), false) = (slot, resident) else {
                        return Ok(());
                    };
                    within(l1, i.tiles(j)?.saturating_mul(slot))?;
                    let [i, j] = if turned { [j, i] } else { [i, j] };
                    tiles(rec, x, i, j, Some(slot))
                };
            let has = |flag| word.contains(flag);
            read(
                1,
                has(GatherFlags::A_RESIDENT),
                word.a_slot(),
                Gather::a_at(h),
                [rows, kt],
                has(GatherFlags::A_TRANSPOSED),
            )?;
            read(
                3,
                has(GatherFlags::B_RESIDENT),
                word.b_slot(),
                Gather::b_at(h),
                [kt, cols],
                has(GatherFlags::B_TRANSPOSED),
            )
        }
        SCATTER => {
            let rows = Span(Scatter::i0(h), Scatter::rows(h));
            let cols = Span(Scatter::j0(h), Scatter::cols(h));
            let last = rows.tiles(cols)?.saturating_sub(1);
            let stride = u64::from(Scatter::stride(h));
            within(Scatter::out_at(h), last.saturating_mul(stride))?;
            tiles(rec, 1, rows, cols, None)
        }
        READ_RUN | WRITE_RUN => run(rec, h),
        FILL_PAD | PAD_WRITE => {
            let count = u64::from(Pad::count(h));
            if extent(Pad::count(h)).is_ok() {
                within(Pad::first(h), count)?;
                within(Pad::stage(h), count * u64::from(SLOT_BYTES))?;
            }
            let ct = TensorRef::decode([rec[1], rec[2]]).map_or(0, |x| x.ct);
            tiles(rec, 1, Span(0, Pad::rt(h)), Span(0, ct), None)
        }
        SELECT_ROWS => {
            let word = SelectRows::word(h);
            let (_, block) = word.block();
            let (count, cols) = (SelectRows::count(h), SelectRows::cols(h));
            let (rows, columns, staged) = if word.is_dense() {
                (SelectRows::bound(h), 1, area(count, cols, 128))
            } else {
                let rows = u64::from(SelectRows::bound(h)) << block.min(4);
                (
                    u32::try_from(rows.div_ceil(32)).unwrap_or(u32::MAX),
                    cols,
                    area(1, cols, u64::from(SLOT_BYTES)),
                )
            };
            within(SelectRows::idx_at(h), u64::from(SLOT_BYTES))?;
            within(SelectRows::stage_at(h), staged)?;
            table(rec, rows, Span(SelectRows::j0(h), columns))
        }
        SCATTER_ROWS => {
            let word = ScatterRows::word(h);
            let (count, cols) = (ScatterRows::count(h), ScatterRows::cols(h));
            let (log, _) = word.rows_log(word.is_dense());
            let staged = if word.is_dense() {
                area(count, cols, 4096 >> log.min(4))
            } else {
                area(1, cols, u64::from(SLOT_BYTES))
            };
            within(ScatterRows::idx_at(h), u64::from(SLOT_BYTES))?;
            within(ScatterRows::stage_at(h), staged)?;
            let rows = ScatterRows::bound(h).div_ceil(1 << log.min(5));
            table(rec, rows, Span(ScatterRows::j0(h), cols))
        }
        GATHER_INDEXED => within(IndexedBy::of(&rec[5]).idx_at, u64::from(SLOT_BYTES)),
        // A run of pokes adds with a check of its own; anything else is no record.
        _ => Ok(()),
    }
}

/// A [`READ_RUN`] or [`WRITE_RUN`]: its tiles by the grid it counts over, as the expansion walks it.
fn run(rec: &[[u32; 8]], h: &[u32; 8]) -> Result<(), MoverError> {
    let along = Span(ReadRun::first(h), ReadRun::count(h));
    if extent(along.1).is_err() {
        return Ok(());
    }
    within(ReadRun::at(h), area(1, along.1, u64::from(SLOT_BYTES)))?;
    let Ok(x) = tensor_slotted(rec, 1) else {
        return Ok(());
    };
    // A write's words past its grid's width name nothing.
    let (flags, rt) = match h[0] {
        READ_RUN => (ReadRun::flags(h), ReadRun::rt(h)),
        _ => (ReadRunFlags::empty(), 0),
    };
    let ct = match ReadRun::ct(h) {
        0 => x.ct,
        ct => ct,
    };
    let (row, col, column_major, turned) = (
        flags.contains(ReadRunFlags::BROADCAST_ROW),
        flags.contains(ReadRunFlags::BROADCAST_COL),
        flags.contains(ReadRunFlags::COLUMN_MAJOR),
        flags.contains(ReadRunFlags::TRANSPOSED),
    );
    if ct == 0 || (column_major && rt == 0) {
        return Ok(());
    }
    if !(row || col || column_major || turned) && ct == x.ct {
        return tiles(rec, 1, Span(0, 1), along, None);
    }
    // The furthest place the run's last step reaches: across its line, or to a line's end if it turned
    // into another.
    let first = u64::from(along.0);
    let last = first + u64::from(along.1 - 1);
    let across = u64::from(if column_major { rt } else { ct });
    let line = last / across;
    let place = if first / across == line {
        last % across
    } else {
        across - 1
    };
    let word = |at: u64| u32::try_from(at).map_err(|_| MoverError::RANGE);
    let (line, place) = (word(line)?, word(place)?);
    let (i, j) = if column_major {
        (place, line)
    } else {
        (line, place)
    };
    let (i, j) = (if row { 0 } else { i }, if col { 0 } else { j });
    let (i, j) = if turned { (j, i) } else { (i, j) };
    tiles(rec, 1, Span(i, 1), Span(j, 1), None)
}

/// The tiles or rows `.0..` of a loop, `.1` of them.
#[derive(Clone, Copy)]
struct Span(u32, u32);

impl Span {
    /// The tiles of a block of these rows by `other`'s columns, none where the expansion refuses either
    /// as an extent. Refused if a tile's row and column, which its port is the sum of, pass a word.
    fn tiles(self, other: Self) -> Result<u64, MoverError> {
        if extent(self.1).is_err() || extent(other.1).is_err() {
            return Ok(0);
        }
        let past_first = u64::from(self.1 - 1) + u64::from(other.1 - 1);
        within(self.0, u64::from(other.0) + past_first)?;
        Ok(u64::from(self.1) * u64::from(other.1))
    }
}

/// The bytes of `rows` rows of `cols` pieces.
fn area(rows: u32, cols: u32, piece: u64) -> u64 {
    (u64::from(rows) * u64::from(cols)).saturating_mul(piece)
}

/// Refuse a range of `bytes` from `at` that ends past what a word holds.
fn within(at: u32, bytes: u64) -> Result<(), MoverError> {
    match u64::from(at).checked_add(bytes) {
        Some(end) if end <= u64::from(u32::MAX) => Ok(()),
        _ => Err(MoverError::RANGE),
    }
}

/// [`tiles`] of a table whose rows an index names: `rows` tile rows of it.
fn table(rec: &[[u32; 8]], rows: u32, cols: Span) -> Result<(), MoverError> {
    match rows.checked_sub(1) {
        Some(last) => tiles(rec, 1, Span(last, 1), cols, None),
        None => Ok(()),
    }
}

/// Refuse the tiles `i` by `j` of the tensor at `rec[at]`, in slots of `slot` bytes (or its own), if a
/// tile's number or the end of its slot passes a word. The last tile is the furthest of each channel's
/// but for those after it in its round, whose furthest is a round before.
fn tiles(
    rec: &[[u32; 8]],
    at: usize,
    i: Span,
    j: Span,
    slot: Option<u64>,
) -> Result<(), MoverError> {
    let Ok(x) = tensor_any(rec, at) else {
        return Ok(());
    };
    if i.tiles(j)? == 0 || x.n == 0 {
        return Ok(());
    }
    let slot = slot.unwrap_or_else(|| x.slot_bytes());
    let (row, col) = (i.0 + (i.1 - 1), j.0 + (j.1 - 1));
    let last = u64::from(row) * u64::from(x.ct) + u64::from(col);
    within(x.first, last)?;
    // Laid by column, a channel holds whole columns, and a slot counts them before the row.
    let (last, slot) = match x.col_tiles {
        0 => (u64::from(x.first) + last, slot),
        tiles => (u64::from(x.ct) - 1, u64::from(tiles) * slot),
    };
    let n = u64::from(x.n);
    for (c, &base) in (0..n).zip(&x.base) {
        if c <= last {
            within(base, ((last - c) / n + 1) * slot)?;
        }
    }
    Ok(())
}
