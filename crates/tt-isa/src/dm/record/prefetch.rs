//! A gather's reads issued a few at a time, ahead of the op that uses them.

use super::by_column::{gather_span, BSpan};
use super::*;

/// A prefetch [`GATHER`]'s reads one at a time: a record with [`GatherFlags::PREFETCH`] and
/// [`GatherFlags::A_RESIDENT`] reads only `B`, tile by tile, and a mover can issue them while it would
/// otherwise wait (`docs/guide/matmul.md`, the prefetch pump). Its entries,
/// in order, are exactly what [`expand_reads`] gives the record, and it refuses what that
/// refuses, as soon as [`PrefetchCursor::new`] or the first [`PrefetchCursor::next`] would.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchCursor {
    b: TensorRef,
    b_at: u32,
    kt: u32,
    cols: u32,
    j0: u32,
    /// `B` read as it lies, transposed by the kernel ([`GatherFlags::B_UNPACK_TRANSPOSE`]).
    unpacked: bool,
    /// `B`'s slot in GDDR and L1, and each read's length ([`GatherWord::b_format`]).
    slot: u32,
    /// A one-channel `B`, read in large pieces ([`BSpan`]), as [`expand_reads`] reads it.
    span: Option<BSpan>,
    next: u32,
}

impl PrefetchCursor {
    /// The cursor of `rec`, or `None` for a record that is not a resident-`A` prefetch
    /// [`GATHER`] (it expands as any record does). The checks are [`expand_reads`]'s, in its
    /// order, up to its first read of `B`.
    pub fn new(rec: &[[u32; 8]]) -> Result<Option<Self>, MoverError> {
        let h = rec[0];
        let word = Gather::word(&h);
        if h[0] != GATHER
            || !word.contains(GatherFlags::PREFETCH)
            || !word.contains(GatherFlags::A_RESIDENT)
            || rec.len() != len(GATHER)
        {
            return Ok(None);
        }
        let (b_at, rows) = (Gather::b_at(&h), Gather::rows(&h));
        let (j0, cols) = (Gather::j0(&h), Gather::cols(&h));
        let a_t = word.contains(GatherFlags::A_TRANSPOSED);
        let b_t = word.contains(GatherFlags::B_TRANSPOSED);
        let kt = extent(word.kt())?;
        if word.contains(GatherFlags::B_RESIDENT) {
            return Err(MoverError::RANGE);
        }
        let unpacked = word.contains(GatherFlags::B_UNPACK_TRANSPOSE);
        if unpacked && !b_t {
            return Err(MoverError::RANGE);
        }
        let slot = word.b_slot()? as u32;
        if word.b_transpose_refused() {
            return Err(MoverError::RANGE);
        }
        word.a_slot()?;
        if (b_t && !unpacked) || word.contains(GatherFlags::STREAM) {
            return Err(MoverError::RANGE);
        }
        let (_, cols) = (extent(rows)?, extent(cols)?);
        let (_, b) = (tensor_any(rec, 1)?, tensor_any(rec, 3)?);
        if !slot_agrees(&b, u64::from(slot)) {
            return Err(MoverError::RANGE);
        }
        let span = gather_span(rec, &b, word, b_at, kt, j0, cols, slot)?;
        let thin = word.rows();
        if thin > 16 || (thin != 0 && a_t) {
            return Err(MoverError::RANGE);
        }
        Ok(Some(PrefetchCursor {
            b,
            b_at,
            kt,
            cols,
            j0,
            unpacked,
            slot,
            span,
            next: 0,
        }))
    }

    /// Reads in all.
    fn reads(&self) -> u32 {
        match &self.span {
            Some(s) => s.count(),
            None => self.kt * self.cols,
        }
    }

    /// Reads not yet given.
    pub fn left(&self) -> u32 {
        self.reads() - self.next
    }
}

/// Each read in turn (a refusal where [`expand_reads`] would refuse), then `None`.
impl Iterator for PrefetchCursor {
    type Item = Result<[u32; 8], u32>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.reads() {
            return None;
        }
        if let Some(span) = &self.span {
            let read = span.read_by_column(&self.b, self.next);
            self.next += 1;
            return Some(Ok(read));
        }
        let (kk, j) = (self.next / self.cols, self.next % self.cols);
        self.next += 1;
        let at = if self.unpacked {
            self.b.tile_in(self.j0 + j, kk, u64::from(self.slot))
        } else {
            self.b.tile_in(kk, self.j0 + j, u64::from(self.slot))
        };
        Some(at.map_err(u32::from).map(|(ch, off)| {
            Move {
                op: MoveOp::Read,
                channel: ch,
                port: (kk + self.j0 + j) % PORTS,
                offset: off,
                l1: self.b_at + (kk * self.cols + j) * self.slot,
                len: self.slot,
            }
            .encode()
        }))
    }
}
