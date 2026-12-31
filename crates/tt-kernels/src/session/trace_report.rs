//! What a stored or captured trace holds: its barriers, ops, sections, regions and footprint.

use tt_device::Transport;

use super::Session;
use crate::tensor::TensorError;
use crate::trace::{self, TraceId};

/// A stored trace region as [`Session::probe_trace_regions`] reads it back: its channel, its
/// offset and its bytes.
#[cfg(any(test, feature = "test-probes"))]
pub type StoredRegion = (u32, u64, Vec<u8>);

/// Each unit's `CALL`s of a trace (channel, offset, entries) and its program store's piece count
/// (`Session::probe_trace_calls`).
#[cfg(any(test, feature = "test-probes"))]
pub type TraceCalls = Vec<Option<(Vec<[u32; 3]>, usize)>>;

impl<T: Transport> Session<T> {
    /// The arrivals a replay of trace `id` adds to the barrier counter: each captured op's
    /// barrier counts the units the op ran on.
    #[doc(hidden)]
    pub fn trace_arrivals(&self, id: TraceId) -> Result<u32, TensorError> {
        Ok(self.traces.find(id)?.barriers)
    }

    /// For each unit, the `BARRIER` entries in trace `id`'s stream: `[arrivals, waits, the
    /// barriers both stand for]` (`None` for a unit the trace does not run on).
    #[doc(hidden)]
    pub fn trace_barrier_entries(&self, id: TraceId) -> Result<Vec<Option<[u32; 3]>>, TensorError> {
        let t = self.traces.find(id)?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map(|u| u.barriers))
            .collect())
    }

    /// The ops trace `id` captured, in order (`crate::trace::OpRecord`).
    pub fn trace_ops(&self, id: TraceId) -> Result<&[trace::OpRecord], TensorError> {
        Ok(&self.traces.find(id)?.ops)
    }

    /// Entries in each reader and writer section trace `id` stores in GDDR, per
    /// unit and then per packet (reader, writer), chunk padding included. The
    /// mover fetches a section [`tt_isa::dm::TRACE_CHUNK_ENTRIES`] at a time.
    pub fn trace_sections(&self, id: TraceId) -> Result<Vec<Vec<u32>>, TensorError> {
        let t = self.traces.find(id)?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map_or_else(Vec::new, |u| u.sections.clone()))
            .collect())
    }

    /// A gate's view of trace `id` as stored (`step307_trace_store_dma`): once everything queued
    /// has run, each unit's stream region (`None` for a unit it does not use) as its channel, its
    /// offset and its bytes read back through the BAR.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    pub fn probe_trace_regions(
        &mut self,
        id: TraceId,
    ) -> Result<Vec<Option<StoredRegion>>, TensorError> {
        self.sync()?;
        let ranges: Vec<Option<Vec<tt_isa::dram::DramRange>>> = self
            .traces
            .find(id)?
            .units
            .iter()
            .map(|u| {
                u.as_ref().map(|u| {
                    u.stream
                        .iter()
                        .filter_map(crate::tensor::Slots::region)
                        .collect()
                })
            })
            .collect();
        let Session { dev, dram, .. } = self;
        let d = dram
            .as_mut()
            .ok_or_else(|| TensorError::Shape("GDDR is not enabled".into()))?;
        ranges
            .into_iter()
            .map(|r| {
                r.map(|pieces: Vec<tt_isa::dram::DramRange>| {
                    // A stream in pieces: their bytes one after another, named by the first.
                    let mut bytes = Vec::new();
                    for range in &pieces {
                        let mut b = vec![0u8; range.len() as usize];
                        dev.dram_read(&d.w4, *range, &mut b)?;
                        bytes.extend(b);
                    }
                    let first = pieces.first().expect("a stored stream");
                    Ok((u32::from(first.channel().index()), first.offset(), bytes))
                })
                .transpose()
            })
            .collect()
    }

    /// Each unit's `CALL`s of trace `id` (channel, offset, entries: more than one where its stream
    /// is in pieces, `Session::place_pieces`) and how many pieces its program store is in.
    /// Dev-facing.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-probes"))]
    pub fn probe_trace_calls(&self, id: TraceId) -> Result<TraceCalls, TensorError> {
        let t = self.traces.find(id)?;
        Ok(t.units
            .iter()
            .map(|u| u.as_ref().map(|u| (u.calls.clone(), u.program_store.len())))
            .collect())
    }

    /// What trace `id` costs each unit (`None` for a unit it does not use): its
    /// stream's entries by op and its chunk padding, the GDDR bytes the stream and its
    /// sections take, and the program-cache bytes the trace pins, against the cache's
    /// size. The two limits that bound a trace are the program cache and GDDR, so a
    /// change that touches traces reports these beside its replay time.
    pub fn trace_footprint(
        &self,
        id: TraceId,
    ) -> Result<Vec<Option<trace::UnitFootprint>>, TensorError> {
        let t = self.traces.find(id)?;
        Ok(t.units
            .iter()
            .zip(&self.units)
            .map(|(ut, unit)| {
                let ut = ut.as_ref()?;
                // Its own programs, as it restores them: another trace's may lie at their
                // addresses now.
                let region = unit.programs.region();
                // A segmented trace's programs: its first segment's and those its stream copies,
                // each once.
                let distinct: std::collections::HashSet<(u64, u64)> = ut
                    .programs
                    .iter()
                    .chain(&ut.stream_programs)
                    .map(|(at, _, hash)| (*at, *hash))
                    .collect();
                let copied = |k: &u32| 4 * ut.stream_programs[*k as usize].1.len() as u64;
                let by_hash: Vec<(u64, u32)> = {
                    let mut seen = std::collections::HashSet::new();
                    ut.programs
                        .iter()
                        .chain(&ut.stream_programs)
                        .filter(|(_, _, hash)| seen.insert(*hash))
                        .map(|(_, words, hash)| (*hash, words.len() as u32 * 4))
                        .collect()
                };
                Some(trace::UnitFootprint {
                    stream: ut.composition.clone(),
                    top_level_entries: ut.top_level_entries,
                    top_level_padding: ut.top_level_padding,
                    closing_entries: ut.closing_entries,
                    gddr_bytes: ut.gddr_bytes,
                    borrowed_regions: ut.borrowed.len() as u32,
                    program_store_bytes: ut
                        .program_store
                        .iter()
                        .filter_map(crate::tensor::Slots::region)
                        .map(tt_isa::dram::DramRange::len)
                        .sum(),
                    programs: match ut.stream_programs.is_empty() {
                        true => ut.programs.len() as u32,
                        false => distinct.len() as u32,
                    },
                    program_bytes: ut
                        .programs
                        .iter()
                        .chain(ut.stream_programs.iter().filter(|(at, _, hash)| {
                            !ut.programs.iter().any(|(a, _, h)| a == at && h == hash)
                        }))
                        .map(|(_, words, _)| words.len() as u64 * 4)
                        .sum(),
                    stream_restores: ut.stream_copies.len() as u32,
                    stream_restore_bytes: ut.stream_copies.iter().map(copied).sum(),
                    store_by_residue_bytes: {
                        let mut seen = std::collections::HashSet::new();
                        ut.programs
                            .iter()
                            .chain(&ut.stream_programs)
                            .filter(|(at, _, hash)| seen.insert((*hash, at % 64)))
                            .map(|(_, words, _)| words.len() as u64 * 4)
                            .sum()
                    },
                    store_by_hash_bytes: by_hash.iter().map(|&(_, b)| u64::from(b)).sum(),
                    store_hashes: by_hash,
                    cache_held_bytes: unit.programs.held_bytes(),
                    cache_bytes: region.end - region.base,
                })
            })
            .collect())
    }

    /// Every unit with lists the host has not seen finish, from the host's record alone (no device
    /// access): its tile, its oldest such list (number and name: the last seen finished is the one
    /// before), how many, and the newest issued. What a failure's report names first, on both cards.
    pub(crate) fn unfinished_lists(&self) -> Vec<String> {
        self.units
            .iter()
            .filter_map(|unit| {
                let (first, last) = (unit.queued.front()?, unit.queued.back()?);
                Some(format!(
                    "({}, {}): oldest unfinished {} `{}`, {} queued, newest issued {} `{}`",
                    unit.tile.x(),
                    unit.tile.y(),
                    first.number,
                    first.what,
                    unit.queued.len(),
                    last.number,
                    last.what
                ))
            })
            .collect()
    }

    /// Unit `u`'s lists still queued on the host's record, number and name, oldest first: what a
    /// failure's report names first, with no device access.
    pub(crate) fn queued_lists(&self, u: usize) -> Vec<(u32, &'static str)> {
        self.units
            .get(u)
            .map(|unit| unit.queued.iter().map(|q| (q.number, q.what)).collect())
            .unwrap_or_default()
    }

    /// Unit `u`'s last list queued and last finished, for a failure's report (`None`: its mover
    /// is not running). Two reads; never on the normal path.
    pub(crate) fn queue_ends(&mut self, u: usize) -> Option<(u32, u32)> {
        let Session { dev, units, .. } = self;
        let unit = units.get(u)?;
        let (r, m) = (unit.resident.as_ref()?, unit.mover.as_ref()?);
        m.queue_state(dev, r.window()).ok()
    }
}
