//! A plan applied to a capture: the moves of its resident tensors, sent into L1.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::{record, words};

use crate::job::records;

use super::delivery::rectangles;
use super::from_capture::plain;
use super::index::Index;
use super::verify::CheckedAllocs;
use super::{Graph, Place, Plan, UNICAST_READERS};

/// A plan applied to a capture of the same graph (`docs/guide/l1-residency.md`):
/// what the planned capture's ops' lists become, op by op, so its resident tensors move between
/// units' L1 and never through GDDR.
///
/// The planned capture allocates the same tensors in the same order as the plan pass, so a
/// tensor is known by its place in the capture's allocations. Each resident tensor `t` holds, on
/// every unit that reads it, the tiles that unit reads (over all its readers), in tile order,
/// from `region_base + offset(t)`, a slot each. So:
/// - a whole move that **reads** a resident tensor on unit `u` (a plain `READ`, or one a
///   `READ_RUN` without flags expands to) becomes a read of `u`'s own region over the NoC
///   (`op::READ_L1` of its own tile);
/// - a whole move that **writes** one (a plain `WRITE`, or one a `WRITE_RUN` expands to) becomes,
///   for each address the tile has on the units that read it, an `op::WRITE_L1` to the writing
///   unit itself and one `op::WRITE_L1_MCAST` a rectangle of the others (a single tile, a
///   `WRITE_L1`).
///
/// A dropped tensor's writes ([`Plan::dropped`]) go nowhere: removed from the list.
///
/// A held tensor ([`Plan::held`], [`Rows::Held`]) is held by its holders alone, each holding the
/// tiles its readers read: a read becomes an `op::READ_L1` of the reader's holder's region, and a
/// write one `op::WRITE_L1` to each holder of the tile, no multicast. Reads of consecutive slots from
/// one tile into consecutive slots are one `READ_L1`, up to a request.
///
/// A record that touches a resident tensor is rewritten whole, so all its moves must; anything
/// else is a planned capture that is not its plan's, refused by name.
///
/// [`Rows::Held`]: super::Rows::Held
#[derive(Debug)]
pub struct Applied {
    pub graph: Graph,
    pub plan: Plan,
    /// Each op's shape in the plan pass ([`crate::trace::OpRecord::shape`]): the planned capture's
    /// must equal it, op for op.
    pub shapes: Vec<u64>,
    /// Where the region begins on every unit.
    pub region_base: u64,
    /// The session's units' coordinates, by unit.
    pub coords: Vec<(u8, u8)>,
    /// Per tensor, per unit that reads it: the tiles it holds, in address order.
    holds: Vec<BTreeMap<usize, Vec<u32>>>,
    /// The (op, unit) lists that move a resident or dropped tensor in the plan pass, made when
    /// first asked ([`Applied::touches`]; forgotten when the plan changes).
    touched: std::sync::OnceLock<BTreeSet<(usize, usize)>>,
    /// Prefix of `allocs` already validated during the current capture's [`Applied::check_op`]
    /// sequence, avoiding O(ops * allocs) re-scans.
    pub(super) checked_allocs: std::sync::Mutex<CheckedAllocs>,
    /// What the L2 graph's passes decided for the planned capture's tile ops
    /// ([`crate::graph::Decisions`]): none yet (G0).
    pub decisions: std::sync::Arc<crate::graph::Decisions>,
}

impl Clone for Applied {
    fn clone(&self) -> Self {
        Applied {
            graph: self.graph.clone(),
            plan: self.plan.clone(),
            shapes: self.shapes.clone(),
            region_base: self.region_base,
            coords: self.coords.clone(),
            holds: self.holds.clone(),
            touched: self.touched.clone(),
            checked_allocs: Default::default(),
            decisions: self.decisions.clone(),
        }
    }
}

impl Applied {
    /// `plan` of `graph`, made with its region below `region_base`'s end, for a session of units at
    /// `coords`; `None` if nothing is resident.
    pub fn new(
        graph: Graph,
        plan: Plan,
        shapes: Vec<u64>,
        region_base: u64,
        coords: Vec<(u8, u8)>,
    ) -> Option<Self> {
        if plan.resident().next().is_none() && plan.dropped.is_empty() {
            return None;
        }
        let holds = graph
            .tensors
            .iter()
            .enumerate()
            .map(|(t, tensor)| {
                let per_unit = tensor.read_by();
                match plan.held.get(&t) {
                    Some(h) => per_unit
                        .into_iter()
                        .filter(|(unit, _)| h.holders.contains(unit))
                        .map(|(unit, tiles)| (unit, tiles.into_iter().collect()))
                        .collect(),
                    None => per_unit
                        .into_iter()
                        .map(|(unit, tiles)| (unit, tiles.into_iter().collect()))
                        .collect(),
                }
            })
            .collect();
        Some(Applied {
            graph,
            plan,
            shapes,
            region_base,
            coords,
            holds,
            touched: Default::default(),
            checked_allocs: Default::default(),
            decisions: Default::default(),
        })
    }

    /// Whether op `k`'s lists on unit `u` moved a resident or dropped tensor in the plan pass: the
    /// only lists [`Applied::rewrite`] changes. The others are kept as they are, unread: a
    /// product's gathers expand to every weight tile it reads. A planned capture whose other lists
    /// move one is refused all the same, by [`Applied::verify`].
    pub(crate) fn touches(&self, k: usize, u: usize) -> bool {
        self.touched
            .get_or_init(|| {
                self.plan
                    .resident()
                    .chain(self.plan.dropped.iter().copied())
                    .flat_map(|t| &self.graph.tensors[t].uses)
                    .flat_map(|w| w.reads.keys().chain(w.writes.keys()).map(|&u| (w.op, u)))
                    .collect()
            })
            .contains(&(k, u))
    }

    /// Forget what [`Applied::touches`] found: the plan changed.
    #[cfg(any(test, feature = "test-probes"))]
    pub(crate) fn forget_touches(&mut self) {
        self.touched = Default::default();
        *self
            .checked_allocs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = CheckedAllocs::default();
    }

    /// Whether tensor `t` is resident.
    pub fn resident(&self, t: usize) -> bool {
        matches!(self.plan.place.get(t), Some(Place::Resident { .. }))
    }

    /// Whether tensor `t`'s writes are dropped ([`Plan::dropped`]).
    pub fn dropped(&self, t: usize) -> bool {
        self.plan.dropped.contains(&t)
    }

    /// Where tile `tile` of resident tensor `t` is on unit `u`, if `u` holds it.
    pub(super) fn address(&self, t: usize, u: usize, tile: u32) -> Option<u64> {
        let Place::Resident { offset, .. } = self.plan.place[t] else {
            return None;
        };
        let pos = self.holds[t].get(&u)?.iter().position(|&x| x == tile)?;
        Some(self.region_base + offset + pos as u64 * self.graph.tensors[t].slot_bytes)
    }

    /// The units that hold tile `tile` of `t`, by the address they hold it at.
    fn holders(&self, t: usize, tile: u32) -> BTreeMap<u64, Vec<usize>> {
        let mut by: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for &u in self.holds[t].keys() {
            if let Some(at) = self.address(t, u, tile) {
                by.entry(at).or_default().push(u);
            }
        }
        by
    }

    /// Unit `u`'s list `entries`, of op `k`, rewritten: see [`Applied`]. `index` names the
    /// capture's tensors so far.
    pub(crate) fn rewrite(
        &self,
        index: &Index,
        k: usize,
        u: usize,
        entries: &[[u32; 8]],
    ) -> Result<Vec<[u32; 8]>, String> {
        let mut out = Vec::with_capacity(entries.len());
        for chunk in records(entries) {
            let head = chunk[0];
            if !record::is_record(head[0]) && !plain(None, head) {
                out.extend_from_slice(chunk);
                continue;
            }
            let mut moves = Vec::new();
            let mut other = false;
            let ok = if record::is_record(head[0]) {
                record::expand(chunk, |w| {
                    match words::Move::of(&w) {
                        Some(m) => moves.push(m),
                        None => other = true,
                    }
                    Ok(())
                })
                .is_ok()
            } else {
                moves.extend(words::Move::of(&head));
                true
            };
            let located: Vec<Option<(usize, u32, u64)>> = moves
                .iter()
                .map(|m| {
                    index
                        .locate(m.channel, m.offset)
                        .filter(|&(t, ..)| self.resident(t) || self.dropped(t))
                })
                .collect();
            if located.iter().all(Option::is_none) {
                out.extend_from_slice(chunk);
                continue;
            }
            let whole = record::is_record(head[0]) && plain(Some(head), head) || plain(None, head);
            if !ok || other || !whole || located.iter().any(Option::is_none) {
                return Err(format!(
                    "op {k} on unit {u}: a move of a resident tensor in an entry {:#x} that is not \
                     wholly a plain move of resident tensors",
                    head[0]
                ));
            }
            for (m, at) in moves.iter().zip(located) {
                let (t, tile, byte) = at.expect("checked");
                let (from, len) = (m.l1, m.len);
                if self.dropped(t) {
                    if !m.op.writes() {
                        return Err(format!(
                            "op {k} on unit {u} reads tensor {t}, whose writes are dropped"
                        ));
                    }
                    continue;
                }
                if m.op == words::MoveOp::Read {
                    // A held tensor is read from the reader's holder; any other from its own copy.
                    let src = match self.plan.held.get(&t) {
                        Some(h) => *h.of.get(&u).ok_or_else(|| {
                            format!("op {k}: unit {u} reads held tensor {t} from no holder")
                        })?,
                        None => u,
                    };
                    let held = crate::l1::address(self
                        .address(t, src, tile)
                        .ok_or_else(|| format!("op {k}: unit {u} reads tile {tile} of tensor {t}, which the plan has unit {src} not hold"))?
                        + byte);
                    let (x, y) = self.coords[src];
                    let mut done = 0;
                    while done < len {
                        let len = (len - done).min(tt_isa::noc::niu::MAX_REQUEST_BYTES);
                        let read = words::L1Read {
                            x: u32::from(x),
                            y: u32::from(y),
                            from: held + done,
                            to: m.l1 + done,
                            len,
                        };
                        push_read(&mut out, read);
                        done += len;
                    }
                } else if let Some(h) = self.plan.held.get(&t) {
                    let before = out.len();
                    for &v in &h.holders {
                        let Some(at) = self.address(t, v, tile) else {
                            continue;
                        };
                        let (x, y) = self.coords[v];
                        let to = crate::l1::address(at + byte);
                        out.push(
                            words::L1Write {
                                x: u32::from(x),
                                y: u32::from(y),
                                to,
                                from,
                                len,
                            }
                            .encode(),
                        );
                    }
                    if out.len() == before {
                        return Err(format!(
                            "op {k}: tile {tile} of held tensor {t} has no holder"
                        ));
                    }
                } else {
                    for (at, units) in self.holders(t, tile) {
                        let to = crate::l1::address(at + byte);
                        let me = units.contains(&u).then_some(u);
                        if me.is_some() {
                            let (x, y) = self.coords[u];
                            out.push(
                                words::L1Write {
                                    x: u32::from(x),
                                    y: u32::from(y),
                                    to,
                                    from,
                                    len,
                                }
                                .encode(),
                            );
                        }
                        let others: Vec<(u8, u8)> = units
                            .iter()
                            .filter(|&&v| v != u)
                            .map(|&v| self.coords[v])
                            .collect();
                        // A tile few units read goes to each by unicast: many producers'
                        // path-reserved multicasts serialize (2e), and a unicast to a neighbour
                        // costs no more than one to a rectangle of two.
                        let rects = if others.len() <= UNICAST_READERS {
                            others.iter().map(|&t| (t, t)).collect()
                        } else {
                            rectangles(&others)
                        };
                        for (s, e) in rects {
                            out.push(if s == e {
                                words::L1Write {
                                    x: u32::from(s.0),
                                    y: u32::from(s.1),
                                    to,
                                    from,
                                    len,
                                }
                                .encode()
                            } else {
                                words::L1Multicast {
                                    corners: words::Corners { start: s, end: e },
                                    to,
                                    from,
                                    len,
                                    run: 0,
                                }
                                .encode()
                            });
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Push `read` onto `out`, or lengthen the one before it if this one continues it: the same tile, the next bytes on both sides, within one request.
fn push_read(out: &mut Vec<[u32; 8]>, read: words::L1Read) {
    if let Some(last) = out.last_mut() {
        if let Some(mut l) = words::L1Read::of(last) {
            if (l.x, l.y) == (read.x, read.y)
                && l.from + l.len == read.from
                && l.to + l.len == read.to
                && l.len + read.len <= tt_isa::noc::niu::MAX_REQUEST_BYTES
            {
                l.len += read.len;
                *last = l.encode();
                return;
            }
        }
    }
    out.push(read.encode());
}
