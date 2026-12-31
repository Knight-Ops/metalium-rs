//! Folding the entries that repeat into loops.

use tt_isa::dm;
use tt_isa::dm::op;
use tt_isa::dm::words;

use super::capture::UnitCapture;
use super::encode::{chunked, chunked_len};
use super::op_record::Composition;

/// An entry, a record or a loop block of a list: its first entry, and how many it is.
type Item = (usize, usize);

/// A run of items said as one loop.
struct Fold {
    /// Entries fewer than unlooped.
    saved: usize,
    /// The body's items.
    items: usize,
    reps: usize,
    /// The body's entries.
    body_len: usize,
    /// What a repeat adds to the generation of every kernel op.
    gen_step: u32,
    /// What a repeat adds to other words: each one's place in the body ([`dm::loop_delta_pos`]) and its
    /// step.
    deltas: Vec<(u32, u32)>,
}

impl Fold {
    /// The most saved, then the shortest body, then the most repeats.
    fn rank(&self) -> (usize, std::cmp::Reverse<usize>, usize) {
        (self.saved, std::cmp::Reverse(self.body_len), self.reps)
    }
}

/// Whether `item` may stand in a loop's body.
fn may_repeat(entries: &[[u32; 8]], item: Item) -> bool {
    let w0 = entries[item.0][0];
    dm::Mover::B.permits(w0) && !dm::loop_forbidden_in_body(w0)
}

/// The generation a kernel's entry posts or its wait waits for.
fn generation(e: &[u32; 8]) -> Option<u32> {
    let kernel = words::Kernel::of(e).map(|k| k.generation);
    kernel.or_else(|| words::KernelWait::of(e).map(|w| w.generation))
}

/// The best loop that begins at the first of `items`, if one saves enough.
fn best_fold(entries: &[[u32; 8]], items: &[Item]) -> Option<Fold> {
    // A bounded attention's body is two blocks, its halves in turn: 20 items of 44 entries on a unit
    // that reads three operands and credits three others, 32 of one entry on a unit that copies them.
    // A body fits a chunk with its header and a delta entry.
    const MAX_BODY_ITEMS: usize = 36;
    const MAX_BODY_ENTRIES: usize = 56;
    let is_gen_op = |w0: u32| matches!(w0, op::KERNEL | op::LAUNCH | op::KERNEL_WAIT);
    let max_deltas = dm::LOOP_DELTA_ENTRIES_MAX as usize * dm::LOOP_DELTAS_PER_ENTRY;
    let max_block = dm::TRACE_CHUNK_ENTRIES as usize;
    let mut best: Option<Fold> = None;
    let mut body_len = 0usize;
    for k in 1..=MAX_BODY_ITEMS {
        if 2 * k > items.len() {
            break;
        }
        let last_item = items[k - 1];
        if !may_repeat(entries, last_item) {
            break;
        }
        body_len += last_item.1;
        if body_len > MAX_BODY_ENTRIES {
            break;
        }
        let iter0_start = items[0].0;
        let iter1_start = items[k].0;
        // Item spans in iter 1 must match iter 0 exactly.
        let spans_match = (0..k).all(|j| items[j].1 == items[k + j].1);
        if !spans_match {
            continue;
        }
        let iter0 = &entries[iter0_start..iter0_start + body_len];
        let iter1 = &entries[iter1_start..iter1_start + body_len];
        // Word 0 cannot be stepped by a loop delta (including record continuation entries).
        if (0..body_len).any(|ei| iter0[ei][0] != iter1[ei][0]) {
            continue;
        }
        // Detect whether all top-level KERNEL/LAUNCH/KERNEL_WAIT items share one non-zero gen_step.
        let mut gen_step_opt: Option<u32> = None;
        let mut gen_ok = true;
        let mut rel_ei = 0usize;
        for &(_, span) in &items[..k] {
            if let (Some(from), Some(to)) = (generation(&iter0[rel_ei]), generation(&iter1[rel_ei]))
            {
                let dg = to.wrapping_sub(from);
                if dg == 0 {
                    gen_ok = false;
                    break;
                }
                match gen_step_opt {
                    None => gen_step_opt = Some(dg),
                    Some(prev) if prev != dg => {
                        gen_ok = false;
                        break;
                    }
                    Some(_) => {}
                }
            }
            rel_ei += span;
        }
        let gen_step = if gen_ok { gen_step_opt.unwrap_or(0) } else { 0 };

        // Collect per-(entry, word) deltas; `eff_steps` includes `gen_step` for matching.
        let mut eff_steps = [[0u32; 8]; MAX_BODY_ENTRIES];
        let mut deltas: Vec<(u32, u32)> = Vec::new();
        let mut too_many = false;
        rel_ei = 0;
        'collect: for &(_, span) in &items[..k] {
            let top_gen = gen_step != 0 && is_gen_op(iter0[rel_ei][0]);
            for ei in rel_ei..rel_ei + span {
                for wi in 1..8 {
                    let d = iter1[ei][wi].wrapping_sub(iter0[ei][wi]);
                    eff_steps[ei][wi] = d;
                    if d != 0 && !(top_gen && ei == rel_ei && wi == 1) {
                        if deltas.len() >= max_deltas {
                            too_many = true;
                            break 'collect;
                        }
                        deltas.push((dm::loop_delta_pos(ei as u32, wi as u32), d));
                    }
                }
            }
            rel_ei += span;
        }
        if too_many {
            continue;
        }
        let delta_entries = deltas.len().div_ceil(dm::LOOP_DELTAS_PER_ENTRY);
        let total = 1 + delta_entries + body_len;
        if total > max_block {
            continue;
        }
        // Extend repetition count while every word matches its linear progression.
        let mut reps = 2usize;
        while reps < dm::record::MAX_EXTENT as usize && (reps + 1) * k <= items.len() {
            let r_start = items[reps * k].0;
            let ok_spans = (0..k).all(|j| items[j].1 == items[reps * k + j].1);
            if !ok_spans {
                break;
            }
            let r_entries = &entries[r_start..r_start + body_len];
            let r_u32 = reps as u32;
            let mut matches = true;
            'chk: for ei in 0..body_len {
                if r_entries[ei][0] != iter0[ei][0] {
                    matches = false;
                    break;
                }
                for wi in 1..8 {
                    let want = iter0[ei][wi].wrapping_add(r_u32.wrapping_mul(eff_steps[ei][wi]));
                    if r_entries[ei][wi] != want {
                        matches = false;
                        break 'chk;
                    }
                }
            }
            if !matches {
                break;
            }
            reps += 1;
        }
        let flat = reps * body_len;
        if total + 16 > flat {
            continue;
        }
        let fold = Fold {
            saved: flat - total,
            items: k,
            reps,
            body_len,
            gen_step,
            deltas,
        };
        if best.as_ref().is_none_or(|b| fold.rank() > b.rank()) {
            best = Some(fold);
        }
    }
    best
}

/// Compress repeating B-mover sequences in `entries` into chunk-local `op::LOOP` blocks,
/// calling `on_verbatim(old_entry_idx, new_entry_idx)` for each item emitted unlooped.
/// Every emitted loop expands bit-for-bit to the original entries ([`dm::LoopBlock::each`]).
fn compress_loops_with(
    entries: &[[u32; 8]],
    mut on_verbatim: impl FnMut(usize, usize),
) -> Vec<[u32; 8]> {
    // Split into atomic items (single entries, records, or existing `op::LOOP` blocks).
    let mut items: Vec<Item> = Vec::with_capacity(entries.len());
    let mut pos = 0;
    while pos < entries.len() {
        let span = dm::entry_span(entries[pos]).min(entries.len() - pos);
        items.push((pos, span));
        pos += span;
    }

    let mut out = Vec::with_capacity(entries.len());
    let mut under_skip = false;
    let mut idx = 0;
    while idx < items.len() {
        let (start0, span0) = items[idx];
        let op0 = entries[start0][0];
        if op0 == op::SKIP_IF {
            under_skip = true;
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
            continue;
        }
        if op0 == op::CB {
            under_skip = false;
        }
        if under_skip || !may_repeat(entries, items[idx]) {
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
            continue;
        }

        if let Some(best) = best_fold(entries, &items[idx..]) {
            let block_start = out.len();
            let header = words::Loop {
                reps: best.reps as u32,
                body: best.body_len as u32,
                deltas: best.deltas.len().div_ceil(dm::LOOP_DELTAS_PER_ENTRY) as u32,
                gen_step: best.gen_step,
            };
            out.push(header.encode());
            for chunk in best.deltas.chunks(dm::LOOP_DELTAS_PER_ENTRY) {
                let mut e = [0u32; 8];
                for (p, &(pos_word, step)) in chunk.iter().enumerate() {
                    e[2 * p] = pos_word;
                    e[2 * p + 1] = step;
                }
                out.push(e);
            }
            out.extend_from_slice(&entries[start0..start0 + best.body_len]);
            debug_assert!(
                dm::LoopBlock::decode(&out[block_start..]).is_ok(),
                "compressed loop is not one the mover runs"
            );
            idx += best.reps * best.items;
        } else {
            on_verbatim(start0, out.len());
            out.extend_from_slice(&entries[start0..start0 + span0]);
            idx += 1;
        }
    }
    out
}

/// Compress repeating B-mover sequences in `entries` into chunk-local `op::LOOP` blocks.
#[cfg(test)]
pub(crate) fn compress_loops(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
    compress_loops_with(entries, |_, _| {})
}

/// Compress repeating sequences in a unit capture's B-mover reader sections and top-level stream
/// into chunk-local `op::LOOP` blocks when doing so strictly reduces the number of 64-entry GDDR
/// chunks fetched, keeping `pair_calls`, `sections`, `PAIR_CALL[3]`, and `sections_composition`
/// consistent. NC's writer sections (odd indices) are left untouched.
pub(crate) fn compress_unit_capture(uc: &mut UnitCapture) {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let mut shrank_section = false;
    for p in 0..uc.pair_calls.len() {
        let sec_idx = 2 * p;
        let orig_len = uc.pending_sections[sec_idx].len();
        if orig_len <= chunk {
            continue;
        }
        let compressed = compress_loops_with(&uc.pending_sections[sec_idx], |_, _| {});
        if compressed.len() < orig_len {
            let rechunked = chunked(&compressed);
            if rechunked.len().div_ceil(chunk) < orig_len.div_ceil(chunk) {
                let new_len = rechunked.len() as u32;
                uc.pending_sections[sec_idx] = rechunked;
                uc.sections[sec_idx] = new_len;
                words::PairCall::edit(&mut uc.stream[uc.pair_calls[p]], |c| c.read_count = new_len);
                shrank_section = true;
            }
        }
    }
    if shrank_section {
        let mut comp = Composition::default();
        for sec in &uc.pending_sections {
            comp.add(&Composition::of(sec, sec.len()));
        }
        uc.sections_composition = comp;
    }

    if uc.stream.len() <= chunk {
        return;
    }
    let mut pairs_sorted: Vec<(usize, usize)> = uc
        .pair_calls
        .iter()
        .enumerate()
        .map(|(p, &at)| (at, p))
        .collect();
    pairs_sorted.sort_unstable();
    let mut new_pair_calls = vec![0usize; uc.pair_calls.len()];
    let mut cursor = 0usize;
    let compressed_stream = compress_loops_with(&uc.stream, |old_pos, new_pos| {
        while cursor < pairs_sorted.len() && pairs_sorted[cursor].0 < old_pos {
            cursor += 1;
        }
        if cursor < pairs_sorted.len() && pairs_sorted[cursor].0 == old_pos {
            new_pair_calls[pairs_sorted[cursor].1] = new_pos;
            cursor += 1;
        }
    });
    if chunked_len(&compressed_stream).div_ceil(chunk) < chunked_len(&uc.stream).div_ceil(chunk) {
        uc.stream = compressed_stream;
        uc.pair_calls = new_pair_calls;
    }
}
