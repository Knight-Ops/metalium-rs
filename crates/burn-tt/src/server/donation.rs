//! Buffers whose contents change after they are made: a capture's state, written in place.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::TtError;
use crate::server::attachments::locked;
#[cfg(doc)]
use crate::server::engine::{CacheOps, RowWriteOps, StateOps};
use crate::server::ids::Ids;
use crate::server::queue::run;
use crate::server::{BlockArg, BufferName, Engine, IndexShape, Update};
use crate::TtDevice;
use tt_kernels::index::Repeats;

/// Buffers whose contents something other than the op that made them has
/// written ([`copy_into`], a trace's replays of its inputs): a value derived
/// from one and cached ([`derived`](crate::tensor::TtTensor::derived)) could
/// be stale, so none is kept for them.
static WRITTEN: Mutex<Option<std::collections::HashSet<BufferName>>> = Mutex::new(None);

/// Record that `id`'s contents change after it is made.
pub(crate) fn written_in_place(id: BufferName) {
    locked(&WRITTEN)
        .get_or_insert_with(Default::default)
        .insert(id);
}

/// Has `id` been written after it was made ([`written_in_place`])?
pub(crate) fn is_written_in_place(id: BufferName) -> bool {
    locked(&WRITTEN).as_ref().is_some_and(|w| w.contains(&id))
}

/// Buffers an open capture owns as its state and may write in place
/// (`trace::Donation`), each with its [`write_generation`] when donated. Empty outside a
/// capture with state, so [`donated_since`] is then one atomic load.
static DONATED: Mutex<Option<HashMap<BufferName, u64>>> = Mutex::new(None);

static DONATED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many times a capture has written each buffer in place ([`scatter_rows_into`]).
static GENERATIONS: Mutex<Option<HashMap<BufferName, u64>>> = Mutex::new(None);

/// Give `id` to the open capture as state it may write in place. Anything derived from it
/// and kept is dropped ([`written_in_place`]): the capture changes its contents.
pub(crate) fn donate(id: BufferName) {
    written_in_place(id);
    let generation = write_generation(id);
    let mut d = locked(&DONATED);
    if d.get_or_insert_with(Default::default)
        .insert(id, generation)
        .is_none()
    {
        DONATED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// End `id`'s donation ([`donate`]).
pub(crate) fn undonate(id: BufferName) {
    let mut d = locked(&DONATED);
    if d.as_mut().is_some_and(|d| d.remove(&id).is_some()) {
        DONATED_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// `id`'s generation when the open capture was given it, if it was ([`donate`]).
pub(crate) fn donated_since(id: BufferName) -> Option<u64> {
    if DONATED_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return None;
    }
    locked(&DONATED).as_ref().and_then(|d| d.get(&id).copied())
}

/// How many times a capture has written `id` in place.
pub(crate) fn write_generation(id: BufferName) -> u64 {
    locked(&GENERATIONS)
        .as_ref()
        .and_then(|g| g.get(&id).copied())
        .unwrap_or(0)
}

/// `table` with `values`' row `i` written at its row `indices[i]` (an `[n, 1]` I32 column), in
/// place (`Session::scatter_rows_into`), by the owner of a traced set's state outside any capture
/// (`trace::SharedStateTraces::write_state_block`, a block of rows that is not whole tile rows).
/// The state's handles stay valid, as after [`copy_into`]: no write generation is bumped, and
/// what the host kept from `table` is dropped ([`written_in_place`]).
pub(crate) fn write_state_rows(
    device: TtDevice,
    table: BufferName,
    indices: BufferName,
    values: BlockArg<BufferName>,
) -> Result<(), TtError> {
    written_in_place(table);
    run(device, move |engine, ids| {
        ids.healthy()?;
        let (table, indices, values) = (ids.get(table)?, ids.get(indices)?, ids.block(values)?);
        engine.scatter_rows_into(
            table,
            indices,
            values,
            IndexShape::Column,
            Repeats::LastWins,
        )
    })
}

/// `table` with `values`' row `i` written at its row `indices[i]`, in place
/// (`Session::scatter_rows_into`), for a buffer the open capture owns as its state
/// ([`donate`]). Returns the generation of `table`'s contents after the write: handles made
/// before it are refused from then on ([`crate::tensor::DramRef::current`]).
pub(crate) fn scatter_rows_into(
    device: TtDevice,
    table: BufferName,
    indices: BufferName,
    values: BlockArg<BufferName>,
    at: IndexShape,
    repeats: Repeats,
) -> Result<u64, TtError> {
    write_rows_in_place(device, table, indices, values, Some((at, repeats)))
}

/// [`RowWriteOps::scatter_row_segments_into`] into `table`, a state of the open capture, in place,
/// as [`scatter_rows_into`] writes one: the write's generation of `table`.
pub(crate) fn scatter_row_segments_into(
    device: TtDevice,
    table: BufferName,
    indices: BufferName,
    values: BlockArg<BufferName>,
) -> Result<u64, TtError> {
    write_rows_in_place(device, table, indices, values, None)
}

/// Refuse `id` unless the open capture owns it as its state ([`donate`]).
pub(super) fn is_state(id: BufferName) -> Result<(), TtError> {
    match donated_since(id) {
        Some(_) => Ok(()),
        None => Err(TtError::Device(format!(
            "buffer {id} is not state of the open capture: it is not written in place"
        ))),
    }
}

/// Run `write`, which writes `state` in place, and return the write's generation of it. `state` must
/// be the open capture's.
///
/// Once the capture has failed, or anything before the write has, the write is skipped and nothing
/// is refused here: the capture's end reports the failure, keeping nothing, and may take the step
/// again (`TracedInference::capture_pass_packed`). An error of the step's own op would be a panic
/// in burn-fusion's stream, before the capture's end is reached.
fn write_state(
    device: TtDevice,
    state: BufferName,
    write: impl FnOnce(&mut dyn Engine, &Ids) -> Result<(), TtError> + Send + 'static,
) -> Result<u64, TtError> {
    is_state(state)?;
    run(device, move |engine, ids| {
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        write(engine, ids)
    })?;
    Ok(next_generation(state))
}

/// `values` written into `table` in place: a row at each of `indices`, or, without `whole`, the
/// segments of one row.
fn write_rows_in_place(
    device: TtDevice,
    table: BufferName,
    indices: BufferName,
    values: BlockArg<BufferName>,
    whole: Option<(IndexShape, Repeats)>,
) -> Result<u64, TtError> {
    write_state(device, table, move |engine, ids| {
        let (table, indices, values) = (ids.get(table)?, ids.get(indices)?, ids.block(values)?);
        match whole {
            Some((at, repeats)) => engine.scatter_rows_into(table, indices, values, at, repeats),
            None => engine.scatter_row_segments_into(table, indices, values),
        }
    })
}

/// [`CacheOps::write_blocks`] into `[cache, positions, values]`'s cache, a state of the open
/// capture, in place, as [`scatter_rows_into`] writes one: the write's generation of the cache.
pub(crate) fn write_blocks_into(
    device: TtDevice,
    buffers: [BufferName; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
) -> Result<u64, TtError> {
    write_state(device, buffers[0], move |engine, ids| {
        engine
            .write_blocks(ids.each(buffers)?, &heads, d, Update::InPlace)
            .map(|_| ())
    })
}

/// `table`'s write generation after one more write in place.
pub(super) fn next_generation(table: BufferName) -> u64 {
    let mut g = locked(&GENERATIONS);
    let n = g
        .get_or_insert_with(Default::default)
        .entry(table)
        .or_insert(0);
    *n += 1;
    *n
}

/// [`RowWriteOps::write_row_runs`] into `table`, a state of the open capture ([`donate`]), in
/// place: a short convolution's state advanced by the step, its window's rows over its own. Returns
/// the write's generation of `table`, as [`scatter_rows_into`] does. An engine's refusal (a state
/// placed in parts on two cards) is returned before anything runs.
pub(crate) fn write_row_runs_into(
    device: TtDevice,
    table: BufferName,
    src: BufferName,
    runs: Vec<(usize, usize, usize)>,
) -> Result<u64, TtError> {
    write_state(device, table, move |engine, ids| {
        engine.write_row_runs(ids.get(table)?, ids.get(src)?, &runs)
    })
}

pub fn copy_into(device: TtDevice, src: BufferName, dst: BufferName) -> Result<(), TtError> {
    written_in_place(dst);
    run(device, move |engine, ids| {
        ids.healthy()?;
        engine.copy_into(ids.get(src)?, ids.get(dst)?)
    })
}

/// Have later writes in place keep the padding of each of `buffers` zero, where it is zero now
/// ([`StateOps::keep_zero_padding`]).
pub(crate) fn keep_zero_padding(device: TtDevice, buffers: Vec<BufferName>) -> Result<(), TtError> {
    run(device, move |engine, ids| {
        ids.healthy()?;
        let mut ids = buffers.into_iter().map(|b| ids.get(b));
        ids.try_for_each(|id| engine.keep_zero_padding(id?))
    })
}

/// [`copy_into`] of each `(source, destination)` in one op ([`StateOps::copy_all_into`]).
pub(crate) fn copy_all_into(
    device: TtDevice,
    pairs: Vec<(BufferName, BufferName)>,
) -> Result<(), TtError> {
    for &(_, dst) in &pairs {
        written_in_place(dst);
    }
    run(device, move |engine, ids| {
        ids.healthy()?;
        let pairs = pairs.iter().map(|&(s, d)| Ok((ids.get(s)?, ids.get(d)?)));
        engine.copy_all_into(&pairs.collect::<Result<Vec<_>, TtError>>()?)
    })
}
