//! Rows of resident tensors copied to host memory and back as their tiles lie: the card's own DMA moves
//! them, nothing converts them, and what comes back is what went, bit for bit
//! (`Session::slots_to_host`). For values a program keeps outside the card for a while (a past
//! conversation's keys and values), not for reading them.

use std::sync::Arc;

use burn_backend::TensorMetadata;

use crate::error::TtError;
use crate::server::{self, BufferName};
use crate::tensor::TtTensor;
use crate::TtDevice;

/// Whole tile rows of one tensor, which must outlive their use.
#[derive(Clone, Copy, Debug)]
pub struct TileRows {
    device: TtDevice,
    id: BufferName,
    at: usize,
    rows: usize,
    cols: usize,
}

impl TileRows {
    /// `rows` rows of `t`'s matrix (its dimensions but the last, in order) from row `at` on.
    pub fn of(t: &TtTensor, at: usize, rows: usize) -> Result<Self, TtError> {
        t.ensure_resident();
        let d = t.to_dram();
        let (end, all) = (at + rows, d.buffer.rows);
        let whole = at % 32 == 0 && (end % 32 == 0 || end == all) && end <= all && rows > 0;
        if d.transposed || !t.is_storable() || !whole {
            return Err(TtError::Device(format!(
                "rows {at}..{end} of {:?} {:?} are not whole tiles of a tensor as it lies",
                t.shape(),
                t.dtype()
            )));
        }
        Ok(Self {
            device: t.device,
            id: d.buffer.id,
            at,
            rows,
            cols: d.buffer.cols,
        })
    }

    /// All of `t`.
    pub fn all(t: &TtTensor) -> Result<Self, TtError> {
        t.ensure_resident();
        Self::of(t, 0, t.to_dram().buffer.rows)
    }
}

/// The one device of `groups`, and what its server is told of them.
type Asked = (TtDevice, Vec<Vec<(BufferName, usize, usize)>>);

fn asked(groups: &[Vec<TileRows>]) -> Result<Option<Asked>, TtError> {
    let mut all = groups.iter().flatten();
    let Some(device) = all.next().map(|r| r.device) else {
        return Ok(None);
    };
    if all.any(|r| r.device != device) {
        return Err(TtError::Device("rows of tensors on several cards".into()));
    }
    let of = |g: &Vec<TileRows>| g.iter().map(|r| (r.id, r.at, r.rows)).collect();
    Ok(Some((device, groups.iter().map(of).collect())))
}

/// Each group's tiles, one after another. All of `groups` are on one card.
pub fn rows_to_host(groups: &[Vec<TileRows>]) -> Result<Vec<Vec<u8>>, TtError> {
    let Some((device, of)) = asked(groups)? else {
        return Ok(vec![Vec::new(); groups.len()]);
    };
    for r in groups.iter().flatten() {
        crate::traffic::downloaded(r.rows, r.cols);
        crate::report::downloaded(r.rows, r.cols);
    }
    crate::traffic::timed("rows_to_host", || {
        server::try_run(device, move |engine, ids| {
            ids.healthy()?;
            let of = server::resolved(ids, &of)?;
            engine.rows_to_host(&of)
        })
    })?
}

/// What [`rows_to_host`] brought of rows of the same shapes and storage, into each of `groups`: queued on
/// the card once this returns.
pub fn rows_from_host(groups: &[Vec<TileRows>], from: Vec<Arc<Vec<u8>>>) -> Result<(), TtError> {
    let Some((device, of)) = asked(groups)? else {
        return Ok(());
    };
    for r in groups.iter().flatten() {
        crate::traffic::uploaded(r.rows, r.cols);
        // What is kept on the host from what was there is stale.
        server::written_in_place(r.id);
    }
    crate::traffic::timed("rows_from_host", || {
        server::try_run(device, move |engine, ids| {
            ids.healthy()?;
            let of = server::resolved(ids, &of)?;
            let from: Vec<&[u8]> = from.iter().map(|b| &b[..]).collect();
            engine.rows_from_host(&of, &from)
        })
    })?
}

/// `tiles` consecutive tiles of one packed tensor's placement, from tile `first` on —
/// one run of a column block of an interleaved tensor per tile row, which must outlive
/// their use.
#[derive(Clone, Copy, Debug)]
pub struct TileRun {
    device: TtDevice,
    id: BufferName,
    first: usize,
    tiles: usize,
    bytes: u64,
}

impl TileRun {
    /// `tiles` consecutive tiles of packed `t` from tile `first` on.
    pub fn of(t: &TtTensor, first: usize, tiles: usize) -> Result<Self, TtError> {
        t.ensure_resident();
        let d = t.to_dram();
        let Some(format) = d.buffer.storage.packed() else {
            return Err(TtError::Device(format!(
                "tile runs of {:?} are for a packed tensor",
                t.shape()
            )));
        };
        let all = d.buffer.rows.div_ceil(32) * d.buffer.cols.div_ceil(32);
        if d.transposed || !t.is_storable() || tiles == 0 || first + tiles > all {
            return Err(TtError::Device(format!(
                "tiles {first}..{} of {:?} are not within a tensor as it lies",
                first + tiles,
                t.shape()
            )));
        }
        Ok(Self {
            device: t.device,
            id: d.buffer.id,
            first,
            tiles,
            bytes: tiles as u64 * format.slot_bytes(),
        })
    }
}

/// What [`tile_runs_from_host`] writes of the same runs' bytes, into each of `groups`: queued on
/// the card once this returns. A group's runs take their bytes one after another, in order.
pub fn tile_runs_from_host(
    groups: &[Vec<TileRun>],
    from: Vec<Arc<Vec<u8>>>,
) -> Result<(), TtError> {
    let mut all = groups.iter().flatten();
    let Some(device) = all.next().map(|r| r.device) else {
        return Ok(());
    };
    if all.any(|r| r.device != device) {
        return Err(TtError::Device(
            "tile runs of tensors on several cards".into(),
        ));
    }
    let of: Vec<Vec<(BufferName, usize, usize)>> = groups
        .iter()
        .map(|g| g.iter().map(|r| (r.id, r.first, r.tiles)).collect())
        .collect();
    for r in groups.iter().flatten() {
        crate::traffic::uploaded_bytes(r.tiles, 1, r.bytes);
        // What is kept on the host from what was there is stale.
        server::written_in_place(r.id);
    }
    crate::traffic::timed("tile_runs_from_host", || {
        server::try_run(device, move |engine, ids| {
            ids.healthy()?;
            let of = server::resolved(ids, &of)?;
            let from: Vec<&[u8]> = from.iter().map(|b| &b[..]).collect();
            engine.tile_runs_from_host(&of, &from)
        })
    })?
}
