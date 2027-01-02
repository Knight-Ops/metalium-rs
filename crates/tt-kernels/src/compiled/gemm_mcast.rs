//! A large dense product as a compiled program: `A`'s strips resident in the units that multiply, and
//! `B` read once for each rectangle of them by a unit that does nothing else, which multicasts it
//! ([`crate::matmul::weight_stream`], [`Feed::Spare`]).
//!
//! This module chooses the cut. What it costs is the slower of two things a chunk of `B`: the kernel over it,
//! and its sender, which cannot start one chunk before the last has been acknowledged everywhere.

use super::CompiledProgram;
use crate::between_units::At;
use crate::matmul::weight_stream::{Feed, Shape, Streamed, PARTS, ROWS, WIDTH};
use crate::matmul::{Fidelity, Slots, SrcRoute};
use crate::tensor::{DramAlloc, DramTensor, Elem, Pad, TensorError};

/// `a @ b`, to be compiled ([`Session::compile_gemm`]).
///
/// [`Session::compile_gemm`]: crate::session::Session::compile_gemm
#[derive(Clone, Copy)]
pub struct Gemm<'a> {
    pub a: &'a DramTensor,
    pub b: &'a DramTensor,
    pub fidelity: Fidelity,
    /// The result's element: F32, BF16 or BFP8.
    pub out: Elem,
    /// How it is cut over the units; the quickest by [`estimate`] if not given.
    pub cut: Option<Shape>,
}

impl Gemm<'_> {
    pub(crate) fn compile(
        &self,
        alloc: &mut DramAlloc,
        units: &[At],
    ) -> Result<CompiledProgram, TensorError> {
        let cut = match self.cut {
            Some(cut) => cut,
            None => self.quickest(units).ok_or_else(|| {
                let ([m, k], [_, n]) = (self.a.grid(), self.b.grid());
                TensorError::Shape(format!(
                    "no cut of a [{m}, {k}] by [{k}, {n}] tile product for {} units and their L1",
                    units.len()
                ))
            })?,
        };
        let (mut work, l1) = self.streamed(cut).placed_work(alloc, units, None)?;
        work.desc.name = "compiled matmul";
        let flops = 2 * self.a.rows as u64 * self.a.cols as u64 * self.b.cols as u64;
        Ok(CompiledProgram {
            tiles: units[..work.jobs.len()].to_vec(),
            work,
            l1,
            pad: Pad::Zero,
            flops,
            fidelity: self.fidelity,
        })
    }

    fn streamed(&self, shape: Shape) -> Streamed<'_> {
        Streamed {
            a: self.a,
            b: self.b,
            shape,
            feed: Feed::Spare,
            fidelity: self.fidelity,
            out: self.out.into(),
        }
    }

    /// The cut of the least [`estimate`] that `units` have seats and L1 for.
    pub(super) fn quickest(&self, units: &[At]) -> Option<Shape> {
        let ([mt, kt], [_, nt]) = (self.a.grid(), self.b.grid());
        let slots = SrcRoute::edges(self.a.format(), self.b.format())?.slots();
        let mut cuts = Vec::new();
        for rows in 1..=ROWS {
            for parts in 1..=PARTS {
                let k_part = kt.div_ceil(parts);
                // A unit at least must be left to send.
                let most = units.len().saturating_sub(1) / (mt.div_ceil(rows) * parts);
                for groups in 1..=most.min(nt) {
                    for chunks in 1..=k_part.min(MOST_CHUNKS) {
                        cuts.push(Shape {
                            rows,
                            kq: k_part.div_ceil(chunks),
                            parts,
                            groups,
                            ring: RING,
                        });
                    }
                }
            }
        }
        let time = |&cut: &Shape| estimate([mt, kt, nt], cut, slots, self.fidelity);
        cuts.sort_by(|a, b| time(a).total_cmp(&time(b)));
        cuts.into_iter().find(|&cut| self.streamed(cut).fits(units))
    }
}

/// Chunks a unit's ring holds: one under the kernel, one landed, one on its way. Two, which leave room for
/// larger chunks, and more than three lost (`docs/learnings/failed-approaches.md`, "Weight streaming's senders").
const RING: usize = 3;
/// The most chunks a subblock's `K` is cut in: its lists go in one.
const MOST_CHUNKS: usize = 12;

/// What `[m, k, n]` tiles cut as `s` take on a card, us.
fn estimate([mt, kt, nt]: [usize; 3], s: Shape, slots: Slots, fidelity: Fidelity) -> f64 {
    let k_part = kt.div_ceil(s.parts);
    let chunks = k_part.div_ceil(s.kq) as f64;
    let subblocks = nt.div_ceil(s.groups).div_ceil(WIDTH) + s.parts - 1;
    // Every unit reads its strip of `A` before its first subblock ends, at GDDR's rate.
    let units = mt.div_ceil(s.rows) * s.parts * s.groups;
    let strips = (units * s.rows * k_part) as f64 * f64::from(slots.a) / GDDR;
    let pairs = (s.rows * WIDTH * s.kq) as f64;
    let kernel = pairs * PAIR * f64::from(fidelity.phases()) + CHUNK;
    let bytes = (s.kq * WIDTH) as f64 * f64::from(slots.b);
    let send = SEND + bytes / MULTICAST;
    strips + subblocks as f64 * (chunks * kernel.max(send) + SUBBLOCK)
}

/// GDDR's rate for whole strips, bytes a us.
const GDDR: f64 = 500e3;
/// A tile pair's time in the Matrix Unit a fidelity phase, us.
const PAIR: f64 = 16.0 / 1350.0;
/// What a chunk costs its kernel beyond its pairs, and a subblock beyond its chunks, us.
const CHUNK: f64 = 1.0;
const SUBBLOCK: f64 = 3.0;
/// What a chunk costs its sender beyond its bytes (its credits, its acknowledgements and its count), us,
/// and the rate of the bytes, a us.
const SEND: f64 = 2.9;
const MULTICAST: f64 = 66e3;
