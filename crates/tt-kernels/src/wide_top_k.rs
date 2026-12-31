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

use tt_isa::dm::{record, words, TILE_DATA, TILE_SLOT};

use crate::code::Programs;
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
}

/// One level: a job a segment, each row's `k` best of every segment, or at the last level
/// ([`Level::is_last`]) the ids, `fill` past them.
pub fn level(alloc: &mut DramAlloc, from: Level<'_>, k: usize, fill: u32) -> Result<Work> {
    let Level {
        dense,
        places,
        rows,
        limits,
    } = from;
    let n = from.tiles();
    // The tiles from one row's to the next's: the ids' follow the keys'.
    let stride = if limits.is_some() { n } else { 2 * n };
    if rows == 0
        || places == 0
        || !(1..=MAX_K).contains(&k)
        || dense.grid() != [rows * stride, 1]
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
            limits.expect("a choice's limits", Elem::I32)?;
        }
        None => dense.expect("a choice's survivors", Elem::I32)?,
    }
    let last = from.is_last();
    // A program for each shape of segment: the whole ones', and the last's where it is shorter.
    let node = |s: usize| Node {
        places: (places - s * SEGMENT).min(SEGMENT),
        k,
        scores: limits.is_some(),
        last,
    };
    let program = |node: Node| -> Result<_> {
        static KEPT: KeptPrograms<Node, Arc<(choose_ids::Layout, Programs)>> =
            KeptPrograms::new("wide top-k programs");
        let kept = KEPT.get_or_try_build(node, (), |keep, &node, ()| {
            let layout = choose_ids::plan_layout_in(node, crate::l1::arena())
                .map_err(|e| TensorError::Shape(e.to_string()))?;
            let programs = keep.programs(choose_ids::roles(&layout, node));
            Ok::<_, TensorError>(Arc::new((layout, programs)))
        })?;
        Ok((node, kept))
    };
    let mut programs = vec![program(node(0))?];
    let tail = node(from.segments() - 1);
    if tail != programs[0].0 {
        programs.push(program(tail)?);
    }
    let next = from.survivors(k).div_ceil(1024);
    let out = match last {
        true => DramTensor::alloc_elem(alloc, rows, k, Elem::I32)?,
        false => DramTensor::alloc_elem(alloc, 32 * rows * 2 * next, 32, Elem::I32)?,
    };
    out.set_pad(Pad::Undefined);
    let table = dense.tensor_ref().encode();
    let mut jobs = Vec::with_capacity(rows * from.segments());
    for (r, s) in (0..rows).flat_map(|r| (0..from.segments()).map(move |s| (r, s))) {
        let shape = node(s);
        let (node, made) = programs.iter().find(|p| p.0 == shape).unwrap();
        let (layout, programs) = &**made;
        let first = s * SEGMENT;
        let tiles = node.places.div_ceil(1024);
        let run = |tile: usize, at: u64| {
            [
                record::ReadRun {
                    first: tile as u32,
                    count: tiles as u32,
                    at: at as u32,
                    flags: record::ReadRunFlags::empty(),
                    ct: 1,
                    rt: 0,
                }
                .encode(),
                table[0],
                table[1],
            ]
        };
        let mut gather = Vec::new();
        if let Some(limits) = limits {
            gather.push(layout.base_entry(first));
            // The face row that holds row `r`'s limit, to the slot's first.
            let (from, q) = (limits.tile(r / 32, 0), r % 32);
            gather.push(
                words::Move {
                    op: words::MoveOp::Read,
                    channel: u32::from(from.channel().index()),
                    port: (r % tt_isa::dram::PORTS as usize) as u32,
                    offset: (from.offset() + TILE_DATA) as u32
                        + (q / 16 * 2048 + q % 16 * 64) as u32,
                    l1: (layout.limit_at + TILE_DATA) as u32,
                    len: 64,
                }
                .encode(),
            );
        }
        let tile = r * stride + first / 1024;
        gather.extend(run(tile, layout.in_at));
        if limits.is_none() {
            gather.extend(run(tile + n, layout.ids_at));
        }
        let mut scatter = vec![layout.compact_entry(*node, first, fill)];
        let mut write = |to: tt_isa::dram::DramRange, at: u64, from: u64, bytes: u32| {
            scatter.push(
                words::Move {
                    op: words::MoveOp::Write,
                    channel: u32::from(to.channel().index()),
                    port: 0,
                    offset: (to.offset() + TILE_DATA + at) as u32,
                    l1: from as u32,
                    len: bytes,
                }
                .encode(),
            );
        };
        if last {
            // Sixteen ids a face row, each into row `r`.
            let q = (r % 32) as u64;
            for run in 0..k.div_ceil(16) {
                let face = 2 * (q / 16) + run as u64 % 2;
                write(
                    out.tile(r / 32, run / 2),
                    face * 1024 + q % 16 * 64,
                    layout.flags_at + u64::from(tt_isa::compact::run_at(run as u32)),
                    64,
                );
            }
        } else {
            for (half, (part, from)) in (0..kept(k) / 512)
                .flat_map(|h| [(h, (0, layout.keys_at)), (h, (next, layout.flags_at))])
            {
                let to = s * kept(k) / 512 + half;
                write(
                    out.tile(r * 2 * next + part + to / 2, 0),
                    to as u64 % 2 * 2048,
                    from + half as u64 / 2 * TILE_SLOT + TILE_DATA + half as u64 % 2 * 2048,
                    2048,
                );
            }
        }
        jobs.push(vec![
            Step::List {
                what: "wide top-k gather",
                entries: gather,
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
