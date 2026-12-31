//! The ids of each row's `k` largest scores, `k` up to 2,047, over rows of any length
//! ([`crate::sfpu::choose_ids`] is one node of the tree, and says why it is exact): the jobs of one
//! level. [`crate::session::Session::wide_top_k_ids`] runs them until one segment a row is left.
//!
//! **A level's row** is dense ([`crate::tensor::pack_rows`]' form): the first level's is the scores,
//! a later one's the survivors' keys, then as many tiles of their ids. Segment `s` writes its
//! survivors at place `s` [`kept`] of the next, whole half tiles, so no two jobs write one byte.
//!
//! **The result** is an I32 `[rows, k]`, each row's ids ascending. A row with fewer than `k` scores
//! that count has them first and `fill` after them, so how many of its places are ids is
//! `min(limit, k)`, which needs no reading back.

use std::sync::Arc;
use tt_isa::l1::SLOT_DATA;

use crate::code::Programs;
use crate::job::{read_bytes, read_run, slot, write_bytes, Entry};
use crate::memo::KeptPrograms;
use crate::sfpu::choose_ids::{self, kept, Node, MAX_K, SEGMENT};
use crate::tensor::{DramAlloc, DramTensor, Elem, Pad, Result, Step, TensorError, Work};

/// The rows one level chooses from.
#[derive(Clone, Copy)]
pub struct Level<'a> {
    /// Each row's dense tiles, one row after another; past the first level its keys' then its ids'.
    pub dense: &'a DramTensor,
    /// The places of a row.
    pub places: usize,
    pub rows: usize,
    /// The first level's: an I32 `[rows, 1]`, how many of each row's first scores count.
    pub limits: Option<&'a DramTensor>,
}

impl Level<'_> {
    fn tiles(&self) -> usize {
        self.places.div_ceil(1024)
    }

    /// The tiles from one row's to the next's: the ids' follow the keys'.
    fn stride(&self) -> usize {
        match self.limits {
            Some(_) => self.tiles(),
            None => 2 * self.tiles(),
        }
    }

    /// The jobs a row is.
    pub fn segments(&self) -> usize {
        self.places.div_ceil(SEGMENT)
    }

    /// Whether its result is the choice's: one segment a row.
    pub fn is_last(&self) -> bool {
        self.segments() == 1
    }

    /// The places of a row of its survivors.
    pub fn survivors(&self, k: usize) -> usize {
        self.segments() * kept(k)
    }

    /// Refuses operands that are not a choice's of `k`.
    fn check(&self, k: usize) -> Result<()> {
        let Level {
            dense,
            places,
            rows,
            limits,
        } = *self;
        if rows == 0
            || places == 0
            || !(1..=MAX_K).contains(&k)
            || dense.grid() != [rows * self.stride(), 1]
            || limits.is_some_and(|l| [l.rows, l.cols] != [rows, 1])
            || (limits.is_none() && places % 512 != 0)
        {
            return Err(TensorError::Shape(format!(
                "the {k} best of {places} places in each of {rows} rows: dense rows [{}, {}], limits \
                 {:?}; 1 to {MAX_K} of whole tiles, a limit a row",
                dense.rows,
                dense.cols,
                limits.map(|l| [l.rows, l.cols]),
            )));
        }
        match limits {
            Some(limits) => {
                dense.expect("a choice's scores", Elem::F32)?;
                limits.expect("a choice's limits", Elem::I32)
            }
            None => dense.expect("a choice's survivors", Elem::I32),
        }
    }

    /// Segment `s` of row `r`, of `places` places, read: the scores behind the row's limit, or the keys
    /// and their ids.
    fn read(&self, layout: &choose_ids::Layout, [r, s]: [usize; 2], places: usize) -> Vec<Entry> {
        let first = s * SEGMENT;
        let tile = r * self.stride() + first / 1024;
        let run = |tile: usize, at: u32| {
            let tiles = tile..tile + places.div_ceil(1024);
            read_run(&self.dense.tensor_ref(), tiles, 1, at)
        };
        let Some(limits) = self.limits else {
            let ids = run(tile + self.tiles(), layout.ids_at);
            return [run(tile, layout.in_at), ids].concat();
        };
        // The face row that holds row `r`'s limit, to the slot's first.
        let q = r % 32;
        let row = SLOT_DATA + (q / 16 * 2048 + q % 16 * 64) as u32;
        let to = layout.limit_at + SLOT_DATA;
        let mut entries = vec![
            layout.base_entry(first),
            read_bytes(limits.tile(r / 32, 0), row..row + 64, r, to),
        ];
        entries.extend(run(tile, layout.in_at));
        entries
    }
}

/// One level: a job a segment, each row's `k` best of every segment, or at the last level
/// ([`Level::is_last`]) the ids, `fill` past them.
pub fn level(alloc: &mut DramAlloc, from: Level<'_>, k: usize, fill: u32) -> Result<Work> {
    from.check(k)?;
    let Level {
        dense,
        places,
        rows,
        limits,
    } = from;
    let last = from.is_last();
    // A program for each shape of segment: the whole ones', and the last's where it is shorter.
    let node = |s: usize| Node {
        places: (places - s * SEGMENT).min(SEGMENT),
        k,
        scores: limits.is_some(),
        last,
    };
    let end = from.segments() - 1;
    let whole = kernel(node(0))?;
    let tail = match node(end) == node(0) {
        true => whole.clone(),
        false => kernel(node(end))?,
    };
    let next = from.survivors(k).div_ceil(1024);
    let out = match last {
        true => DramTensor::alloc_elem(alloc, rows, k, Elem::I32)?,
        false => DramTensor::alloc_elem(alloc, 32 * rows * 2 * next, 32, Elem::I32)?,
    };
    out.set_pad(Pad::Undefined);
    let mut jobs = Vec::with_capacity(rows * from.segments());
    for (r, s) in (0..rows).flat_map(|r| (0..=end).map(move |s| (r, s))) {
        let (layout, programs) = &**if s == end { &tail } else { &whole };
        let mut scatter = vec![layout.compact_entry(node(s), s * SEGMENT, fill)];
        match last {
            true => write_ids(&mut scatter, layout, &out, [r, k]),
            false => write_survivors(&mut scatter, layout, &out, [r, s, k], next),
        }
        jobs.push(vec![
            Step::List {
                what: "wide top-k gather",
                entries: from.read(layout, [r, s], node(s).places),
            },
            Step::kernel(programs.clone(), layout.init.clone(), None),
            Step::List {
                what: "wide top-k write",
                entries: scatter,
            },
        ]);
    }
    let desc = crate::graph::OpDesc::new("wide top-k", [dense].into_iter().chain(limits), [&out]);
    Ok(Work { out, jobs, desc })
}

/// A segment's layout and programs.
fn kernel(node: Node) -> Result<Arc<(choose_ids::Layout, Programs)>> {
    static KEPT: KeptPrograms<Node, Arc<(choose_ids::Layout, Programs)>> =
        KeptPrograms::new("wide top-k programs");
    KEPT.get_or_try_build(node, (), |keep, &node, ()| {
        let layout = choose_ids::plan_layout_in(node, crate::l1::arena())
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let programs = keep.programs(choose_ids::roles(&layout, node));
        Ok(Arc::new((layout, programs)))
    })
}

/// Row `r`'s `k` ids written to its row of `out`, sixteen a face row.
fn write_ids(
    list: &mut Vec<Entry>,
    layout: &choose_ids::Layout,
    out: &DramTensor,
    [r, k]: [usize; 2],
) {
    let q = (r % 32) as u32;
    for run in 0..k.div_ceil(16) {
        let face = 2 * (q / 16) + run as u32 % 2;
        let row = SLOT_DATA + face * 1024 + q % 16 * 64;
        let from = layout.flags_at + tt_isa::compact::run_at(run as u32);
        list.push(write_bytes(
            from,
            out.tile(r / 32, run / 2),
            row..row + 64,
            0,
        ));
    }
}

/// The survivors of segment `s` of row `r` written to their half tiles of `out`, where a row is `next`
/// tiles of keys and as many of ids.
fn write_survivors(
    list: &mut Vec<Entry>,
    layout: &choose_ids::Layout,
    out: &DramTensor,
    [r, s, k]: [usize; 3],
    next: usize,
) {
    let half = |n: usize| SLOT_DATA + n as u32 % 2 * 2048;
    let halves = kept(k) / 512;
    for h in 0..halves {
        let to = s * halves + h;
        for (part, from) in [(0, layout.keys_at), (next, layout.flags_at)] {
            let tile = out.tile(r * 2 * next + part + to / 2, 0);
            let from = slot(from, h / 2) + half(h);
            list.push(write_bytes(from, tile, half(to)..half(to) + 2048, 0));
        }
    }
}
