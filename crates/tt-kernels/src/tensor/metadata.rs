//! Tensors of constants written from descriptor immediates.

use tt_isa::dm::{face_index, fill, words, TILE_DATA, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::Pad;
use super::work::{scratch, Step, TransferBatch, Work, TRANSFER_SIDE_MAX};
use super::{DramTensor, Elem};
use crate::job::{read_part, write_part, Entry};

/// Materialize shape/index constants from descriptor immediates. This is
/// deliberately separate from tensor upload: traces replay the same metadata
/// without a host data write, and movers only fill/copy raw words.
pub(crate) fn metadata(
    alloc: &mut DramAlloc,
    bits: &[u32],
    dims: [usize; 2],
    elem: Elem,
) -> Result<Work> {
    let [rows, cols] = dims;
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(bits.len()) {
        return Err(TensorError::Shape("invalid metadata dimensions".into()));
    }
    let tiles = [("metadata destination", 1), ("metadata immediate", 1)];
    let [dst, constant] = scratch(crate::l1::arena(), tiles)?;
    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let mut jobs = Vec::with_capacity(out.placement.tiles());
    let mut rereads = false;
    let ct = cols.div_ceil(32);
    for tile in 0..out.placement.tiles() {
        let (i, j) = (tile / ct, tile % ct);
        let mut words = Vec::with_capacity(1024);
        for r in 0..32.min(rows - i * 32) {
            for c in 0..32.min(cols - j * 32) {
                words.push((bits[(i * 32 + r) * cols + j * 32 + c], face_index(r, c)));
            }
        }
        words.sort_unstable();
        let range = out.tile(i, j);
        let mut batches: Vec<TransferBatch> = Vec::new();
        let mut left = &words[..];
        while !left.is_empty() {
            // The first batch clears the tile; a later one reads back what those before it wrote.
            let mut read = match batches.is_empty() {
                true => vec![fill_one(0, constant), copy_one(constant, dst, 0, 1024)],
                false => vec![read_part(range, 0..TILE_SLOT, 0, dst)],
            };
            left = &left[place_words(left, [constant, dst], &mut read)..];
            let write = vec![write_part(dst, range, TILE_DATA..TILE_DATA + 4096, 0)];
            batches.push(TransferBatch { read, write });
        }
        rereads |= batches.len() > 1;
        jobs.push(vec![Step::Transfer {
            what: "resident metadata",
            depth: 1,
            batches,
        }]);
    }
    out.set_pad(Pad::Zero);
    let desc = match rereads {
        // A tile of more than one batch reads back what the batch before wrote.
        true => crate::graph::OpDesc::new("metadata", [&out], [&out]),
        false => crate::graph::OpDesc::new("metadata", [], [&out]),
    };
    Ok(Work { out, jobs, desc })
}

/// The entry that sets the first two datums of the slot at `constant`, of which [`copy_one`] reads the
/// second.
fn fill_one(value: u32, constant: u64) -> Entry {
    words::Fill {
        op: words::FillOp::Words,
        value,
        valid: fill::param(1, 1),
        dst: constant as u32,
    }
    .encode()
}

/// The constant copied to `count` datums of the tile at `dst`, from its datum `at` on.
fn copy_one(constant: u64, dst: u64, at: usize, count: u32) -> Entry {
    let from = constant + TILE_DATA + 4;
    let to = dst + TILE_DATA + at as u64 * 4;
    words::L1Copy {
        op: words::CopyOp::Words,
        src: from as u32,
        dst: to as u32,
        count,
        src_stride: 0,
        dst_stride: 4,
        reps: 0,
        steps: words::RepSteps::NONE,
    }
    .encode()
}

/// Put the first of `words` (`(value, datum)`, equal values together) into the tile at `dst`, as many
/// as one batch takes with what `read` holds already; how many.
///
/// Up to 200 words a batch, fewer when each needs its own fill: a word costs two entries unless it
/// repeats the one before, and a side must fit a packet ([`TRANSFER_SIDE_MAX`]); the word count
/// alone cannot bound it.
fn place_words(words: &[(u32, usize)], [constant, dst]: [u64; 2], read: &mut Vec<Entry>) -> usize {
    let mut prior = None;
    for (taken, &(value, at)) in words.iter().enumerate().take(200) {
        let fresh = prior != Some(value);
        if read.len() + 1 + usize::from(fresh) > TRANSFER_SIDE_MAX {
            return taken;
        }
        if fresh {
            read.push(fill_one(value, constant));
            prior = Some(value);
        }
        read.push(copy_one(constant, dst, at, 1));
    }
    words.len().min(200)
}
