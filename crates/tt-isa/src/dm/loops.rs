//! [`op::LOOP`]: a block of entries run several times over, its header, its deltas and its expansion.

use super::*;

/// Most delta entries a [`op::LOOP`] header may carry (4 `(pos, step)` pairs per entry).
pub const LOOP_DELTA_ENTRIES_MAX: u32 = 8;
/// `(packed_pos, step_i32)` pairs stored in one [`op::LOOP`] delta entry (8 words).
pub const LOOP_DELTAS_PER_ENTRY: usize = 4;

/// Pack `(entry_idx, word_idx)` for a [`op::LOOP`] delta slot (`word_idx` must be in `1..=7`).
pub const fn loop_delta_pos(entry_idx: u32, word_idx: u32) -> u32 {
    (entry_idx << 3) | (word_idx & 7)
}

/// Unpack a [`op::LOOP`] delta position into `(entry_idx, word_idx)`.
pub const fn loop_delta_unpack(pos: u32) -> (usize, usize) {
    ((pos >> 3) as usize, (pos & 7) as usize)
}

/// Build an [`op::LOOP`] header word array.
pub const fn loop_header(count: u32, body_len: u32, delta_entries: u32, gen_step: u32) -> [u32; 8] {
    [op::LOOP, count, body_len, delta_entries, gen_step, 0, 0, 0]
}

/// Total entries consumed by an [`op::LOOP`] block (`1 + delta_entries + body_len`), or `None`
/// if its header is malformed or exceeds [`TRACE_CHUNK_ENTRIES`].
pub const fn loop_span(header: [u32; 8]) -> Option<usize> {
    if header[0] != op::LOOP {
        return None;
    }
    let body_len = header[2];
    let delta_entries = header[3];
    if body_len == 0 || delta_entries > LOOP_DELTA_ENTRIES_MAX {
        return None;
    }
    let total = body_len.saturating_add(1 + delta_entries);
    if total > TRACE_CHUNK_ENTRIES {
        return None;
    }
    Some(total as usize)
}

/// Entries consumed by the entry or compound block starting at `header`: for [`op::LOOP`],
/// its header + deltas + body (when valid); otherwise `record::len(header[0]).max(1)`.
pub const fn entry_span(header: [u32; 8]) -> usize {
    if header[0] == op::LOOP {
        match loop_span(header) {
            Some(n) => n,
            None => 1,
        }
    } else {
        let n = record::len(header[0]);
        if n > 1 {
            n
        } else {
            1
        }
    }
}

/// Whether `op` is forbidden inside an [`op::LOOP`] body (control-flow nesting or global sync).
pub const fn loop_forbidden_in_body(op: u32) -> bool {
    matches!(
        op,
        op::LOOP | op::CALL | op::PAIR_CALL | op::PAIR | op::BARRIER | op::SKIP_IF
    )
}

/// A checked [`op::LOOP`] block, borrowed from the list it is in.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LoopBlock<'a> {
    /// How many times the body runs, at least 2.
    pub reps: u32,
    /// What each repeat adds to the generations its kernel entries name.
    pub gen_step: u32,
    /// Entries of `(position, step)` pairs ([`loop_delta_pos`]), added to the body between repeats.
    pub deltas: &'a [[u32; 8]],
    /// Whole entries and records, each permitted on [`Mover::B`] and in a body.
    pub body: &'a [[u32; 8]],
}

impl<'a> LoopBlock<'a> {
    /// The block at the front of `entries`; a refusal for a header, a delta or a body the mover
    /// does not run.
    pub fn decode(entries: &'a [[u32; 8]]) -> Result<Self, MoverError> {
        let header = *entries.first().ok_or(MoverError::LENGTH)?;
        if header[0] != op::LOOP || header[5..].iter().any(|&v| v != 0) {
            return Err(MoverError::OP);
        }
        let [_, reps, _, delta_entries, gen_step, ..] = header;
        if !(2..=record::MAX_EXTENT).contains(&reps) {
            return Err(MoverError::RANGE);
        }
        let block = loop_span(header)
            .and_then(|span| entries.get(1..span))
            .ok_or(MoverError::LENGTH)?;
        let (deltas, body) = block.split_at(delta_entries as usize);
        for (pos, _) in steps(deltas) {
            let (entry_idx, word_idx) = loop_delta_unpack(pos);
            if word_idx == 0 || entry_idx >= body.len() {
                return Err(MoverError::RANGE);
            }
        }
        let mut k = 0;
        while k < body.len() {
            let head = body[k][0];
            if loop_forbidden_in_body(head) {
                return Err(MoverError::OP);
            }
            if !Mover::B.permits(head) {
                return Err(MoverError::DIRECTION);
            }
            k += record::len(head).max(1);
        }
        if k > body.len() {
            return Err(MoverError::LENGTH);
        }
        Ok(LoopBlock {
            reps,
            gen_step,
            deltas,
            body,
        })
    }

    /// The entries of the list the block takes: its header, its deltas and its body.
    pub const fn span(&self) -> usize {
        1 + self.deltas.len() + self.body.len()
    }

    /// Hand `run` each repeat's number and its body, the deltas of the repeats before it added,
    /// up to the first error.
    pub fn each<E>(&self, mut run: impl FnMut(u32, &[[u32; 8]]) -> Result<(), E>) -> Result<(), E> {
        let mut body = [[0u32; 8]; TRACE_CHUNK_ENTRIES as usize];
        let body = &mut body[..self.body.len()];
        body.copy_from_slice(self.body);
        for rep in 0..self.reps {
            if rep > 0 {
                for (pos, step) in steps(self.deltas) {
                    let (entry_idx, word_idx) = loop_delta_unpack(pos);
                    let word = &mut body[entry_idx][word_idx];
                    *word = word.wrapping_add(step);
                }
            }
            run(rep, body)?;
        }
        Ok(())
    }
}

/// The `(position, step)` pairs of a loop's delta entries, without the empty ones that fill the
/// last entry.
fn steps(deltas: &[[u32; 8]]) -> impl Iterator<Item = (u32, u32)> + '_ {
    deltas
        .iter()
        .flat_map(|d| d.chunks_exact(2))
        .map(|pair| (pair[0], pair[1]))
        .filter(|&pair| pair != (0, 0))
}
