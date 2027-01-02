//! The one path of every product of GDDR tensors: [`Session::product`] and its stages.

use std::ops::Range;

use tt_device::Transport;
use tt_isa::format::TileFormat;

use super::Destination;
use crate::compiled::Rotated;
use crate::matmul::weight_stream::{self, Feed, Shape, Streamed};
use crate::matmul::{Out, SrcRoute};
use crate::session::probes::probing_stale_b;
use crate::session::read_ahead::BusyAnchors;
use crate::session::{HostStage, PrefetchAnchor, Session, PACKED_A_K_TILES, THIN_STREAM_K_TILES};
use crate::tensor::{self, DramTensor, OpPadding, Operand, Product, TensorError};

/// A product whose route is settled, on its way to its jobs: what its stages share.
#[derive(Clone, Copy)]
struct Run<'a> {
    product: Product<'a>,
    to: Destination<'a>,
    /// How the result is packed.
    out: Out,
    /// The units its own jobs are dealt over.
    units: usize,
    budget: u64,
}

impl Run<'_> {
    /// `op(A)`'s rows and columns and `op(B)`'s columns, in tiles.
    fn tiles(&self) -> [usize; 3] {
        self.product.mkn().map(|d| d.div_ceil(32))
    }

    /// Whether `A` has an element whose tiles' face rows are read alone: a block-float one's are not.
    fn reads_a_rows(&self) -> bool {
        matches!(
            self.product.how.route.packed_a(),
            None | Some(TileFormat::BF16)
        )
    }
}

/// A product's operands as its jobs read them. Its handles drop in this order, which is the order the
/// allocator has their slots back in.
struct Forms {
    /// A few rows of `A` stacked ([`tensor::stack_rows`]).
    stacked_a: Option<DramTensor>,
    /// `A`'s one row packed `[K / 32, 32]` ([`tensor::pack_row`]).
    packed_a: Option<DramTensor>,
    /// Copies of `B` and `A` with their padding zeroed, where they needed one.
    zeroed_b: Option<DramTensor>,
    zeroed_a: Option<DramTensor>,
    /// `A` is read by the face rows it has.
    thin: bool,
    /// The units read their first blocks' `B` ahead (`tile_op::lower`), under the ops since the last
    /// such product: one of few rows over a long `K`.
    streams: bool,
}

/// What a product in a capture reads of its `B` ahead of its own op. Empty where it reads none.
#[derive(Default)]
struct Ahead {
    /// The units past the product's own that each read a job's `B` while the ops before it run.
    idle: Vec<usize>,
    /// By unit, the barrier each of those waits for.
    anchors: Vec<Option<u32>>,
    /// By unit of the product's own, the highest `DATA` address the ops it ran since the last
    /// weight-streaming product planned, if every one of them is known: the bound for reading its first
    /// job's `B` ahead.
    busy: Vec<Option<u64>>,
    /// Between where those units' lists move.
    busy_anchors: Option<BusyAnchors>,
}

impl<T: Transport> Session<T> {
    /// `product`, its result where `to` says: what every product of GDDR tensors runs.
    pub(super) fn product(
        &mut self,
        product: Product<'_>,
        budget: u64,
        to: Destination<'_>,
    ) -> Result<DramTensor, TensorError> {
        let out = tensor::dense_product_out(to.of, "a matmul's result")?;
        let product = self.routed(product)?;
        let (a, b) = (product.a.tensor, product.b.tensor);
        // A single-face TF32 operand has a validated Src transpose route.
        // Conversion is already required by this product; arbitrary storage
        // transpose and physically packed BF16 remain raw-copy operations.
        let route = product.how.route;
        if product.b.transposed && [b.rows, b.cols] == [16, 16] && route == SrcRoute::Tf32FromFp32 {
            let prepared = self.transpose_src_block(b, route)?;
            let straight = Product {
                b: (&prepared).into(),
                ..product
            };
            let result = self.product(straight, budget, to);
            let _ = self.free(prepared);
            return result;
        }
        let need = tensor::MatmulPadding;
        // Only padding along `K` reaches a real datum: an output row reads its row
        // of `op(A)` alone, an output column its column of `op(B)`. An operand
        // whose `K` is whole tiles has no padding there, so it is used as it is
        // (no refill: SmolLM2's projections refilled a `[1, 576]` input's 31
        // padding rows every time), and what it holds past `M` or `N` lands in
        // the output's padding ([`tensor::matmul_padding_off_k`]).
        let off_k = tensor::matmul_padding_off_k(product.a, product.b);
        let needs = |i: usize| match off_k[i] {
            true => tensor::PadNeed::Any,
            false => need.requires(i),
        };
        let zeroed_a = self.meet(a, needs(0))?;
        let zeroed_b = self.meet(b, needs(1))?;
        let run = Run {
            product,
            to,
            out,
            units: self.product_units(product),
            budget,
        };
        let dirty = (off_k[0] && a.pad() != tensor::Pad::Zero)
            || (off_k[1] && b.pad() != tensor::Pad::Zero);
        if let Some(c) = self.rotated_product(&run, [&zeroed_a, &zeroed_b])? {
            if dirty {
                c.set_pad(tensor::Pad::Undefined);
            }
            return Ok(c);
        }
        let streamed = self.weight_stream_shape(&run);
        // Only a stream of whole tile rows packs BFP8 itself.
        if out == Out::Bfp8 && (streamed.is_none() || a.rows % 32 != 0) {
            return self.bfp8_product(&run);
        }
        if self.runs_measured_blocks() && streamed.is_none() {
            self.measure_product(product, budget, run.units);
            self.measure_thin(product, budget, run.units);
        }
        let [m, k, n] = product.mkn();
        self.note_flops(
            2 * m as u64 * k as u64 * n as u64,
            Some(product.how.fidelity),
        );
        let forms = self.product_forms(&run, [zeroed_a, zeroed_b])?;
        let ahead = self.product_ahead(&run, &forms);
        // Each unit's stream length before the product, to tell the units that take part in it.
        let before = self.stream_lengths();
        // A one-row output over a long `n` also writes its row packed, as an element-wise op's
        // does ([`Session::set_packed_twins`]): the norm after a residual sum reads it.
        let mut twin = None;
        if m == 1 && n % 32 == 0 && to.into.is_none() {
            twin = self.new_twin(1, n, crate::tile_op::matmul::result_elem(out))?;
        }
        let made = match streamed {
            Some(shape) => (self.run_streamed(&run, &forms, shape)).map(|c| (c, false)),
            None => self.run_dealt(&run, &forms, ahead, twin.as_ref()),
        };
        if made.is_ok() && forms.streams {
            self.anchor_weights(&run, &forms, &before);
        }
        let (c, twinned) = made?;
        self.keep_twin(&c, twin.filter(|_| twinned));
        // An operand used with its padding off `K` as it was leaves that padding's
        // image in the output's; a thin read of `A` leaves whatever its L1 slots
        // held past the rows it read.
        let dirty = dirty || forms.thin || forms.packed_a.is_some();
        c.set_pad(match dirty {
            true => tensor::Pad::Undefined,
            false => need.produces(&[a, b]),
        });
        Ok(c)
    }

    /// `product` with the route its operands' formats take, each read as it is, in its own edge format:
    /// a packed one (BF16, BFP8/4/2) unpacked in that format, the product of the values it decodes to
    /// in FP32, bit for bit (`SrcRoute::Edges`, gates `step232`, `step239`, `step241`). Operands no
    /// route reads are refused.
    fn routed<'a>(&self, product: Product<'a>) -> Result<Product<'a>, TensorError> {
        let (a, b) = (product.a.tensor, product.b.tensor);
        // Before any padding fill: an integer tensor is refused untouched.
        for t in [a, b] {
            if matches!(t.elem, tensor::Elem::I32 | tensor::Elem::Bool) {
                t.expect("a matmul", tensor::Elem::F32)?;
            }
        }
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match product.how.route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            other if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {other:?}",
                    a.format(),
                    b.format()
                )))
            }
            other => other,
        };
        if route.packed_a().is_some() && product.a.transposed {
            return Err(TensorError::Shape(
                "a packed `A` is read untransposed: store its transpose".into(),
            ));
        }
        // Every mantissa bit in the phases the edge formats need ([`Session::set_derived_fidelity`]).
        let how = self.arithmetic(route, product.how.fidelity);
        Ok(Product { how, ..product })
    }

    /// The units `product`'s own jobs are dealt over.
    fn product_units(&self, product: Product<'_>) -> usize {
        let [mt, kt, nt] = product.mkn().map(|d| d.div_ceil(32));
        let units = self.spread_for_product(mt * nt * kt);
        // A one-tile-row product over a long `K` streams its weights: GDDR is saturated by
        // `THIN_STREAM_UNITS` units, and more only share it while each pays its own `A` reads and
        // the deal's last round (`silicon_probe_decode_stream`).
        if !self.settings.thin_stream_units || mt != 1 || kt < THIN_STREAM_K_TILES {
            return units;
        }
        units.min(match product.how.route.packed_b() {
            Some(_) => self.settings.thin_stream_count_bf16,
            None => self.settings.thin_stream_count,
        })
    }

    /// Whether a product's blocks are the measured choice. That choice is a trace's: what is timed is a
    /// product inside a trace, which pays its planning once. An eager product pays it every call, which
    /// nothing timed counts (eager training ran 1.5-2.9x slower on measured blocks), so it runs
    /// `Auto`'s.
    fn measures_blocks(&self) -> bool {
        self.settings.block_stream == tensor::BlockStream::Measured && self.capture.is_some()
    }

    /// [`Session::measures_blocks`], with `K` left to the choice.
    fn runs_measured_blocks(&self) -> bool {
        self.measures_blocks() && self.settings.matmul_k_block_limit.is_none()
    }

    /// The shape in which the product streams its weight past resident strips of `A`, if it does.
    fn weight_stream_shape(&self, run: &Run<'_>) -> Option<Shape> {
        let Run { product, to, .. } = run;
        let plain = product.transposed() == [false; 2] && to.runs.is_none() && to.dense.is_none();
        if !(self.settings.weight_stream && self.runs_measured_blocks() && plain) {
            return None;
        }
        let fidelity = product.how.fidelity;
        weight_stream::choose(product.a.tensor, product.b.tensor, fidelity, run.units)
    }

    /// The product passed round the grid ([`crate::compiled::Rotated`]), where its sums may be added so and that is
    /// quicker than its blocks ([`Rotated::pays`]): in a capture, as the blocks are chosen
    /// ([`Session::measures_blocks`]). `zeroed` are the copies of `A` and `B` that [`Session::meet`] made.
    fn rotated_product(
        &mut self,
        run: &Run<'_>,
        zeroed: [&Option<DramTensor>; 2],
    ) -> Result<Option<DramTensor>, TensorError> {
        let Run { product, to, .. } = *run;
        let plain = !product.a.transposed
            && run.out != Out::Bfp8
            && to.into.is_none()
            && to.runs.is_none()
            && to.dense.is_none();
        let free = to.of.sums == tensor::SumOrder::Any;
        if !(free && plain && self.settings.pipeline && self.runs_measured_blocks()) {
            return Ok(None);
        }
        let rotated = Rotated {
            a: zeroed[0].as_ref().unwrap_or(product.a.tensor),
            b: Operand::new(
                zeroed[1].as_ref().unwrap_or(product.b.tensor),
                product.b.transposed,
            ),
            fidelity: product.how.fidelity,
            out: run.out,
            groups: None,
        };
        if !rotated.pays() {
            return Ok(None);
        }
        // One that cannot be cut so, for its size or its units, runs in blocks.
        match self.compile_rotated(&rotated) {
            Ok(program) => self.submit_compiled(program, run.budget).map(Some),
            Err(TensorError::Shape(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// The product made in F32 and converted to BFP8, the packer's work either way and so the same bits.
    fn bfp8_product(&mut self, run: &Run<'_>) -> Result<DramTensor, TensorError> {
        let Destination {
            into, runs, dense, ..
        } = run.to;
        if into.is_some() || runs.is_some() || dense.is_some() {
            return Err(TensorError::Shape(
                "a BFP8 result into a tensor, or of picked rows, is not made".into(),
            ));
        }
        let f32 = Destination::fresh(tensor::Elem::F32.into());
        let wide = self.product(run.product, run.budget, f32)?;
        let narrow = self.bfp_from_f32(&wide, crate::bfp::BfpFormat::Bfp8);
        self.free(wide)?;
        narrow.map(DramTensor::from_bfp)
    }

    /// The product's operands in the forms its jobs read, `A`'s row packed or its rows stacked first
    /// where that pays. `zeroed` are the copies of `A` and `B` that [`Session::meet`] made.
    fn product_forms(
        &mut self,
        run: &Run<'_>,
        [zeroed_a, zeroed_b]: [Option<DramTensor>; 2],
    ) -> Result<Forms, TensorError> {
        let &Run {
            product,
            units,
            budget,
            ..
        } = run;
        let a = product.a.tensor;
        let ([m, ..], [mt, kt, _]) = (product.mkn(), run.tiles());
        let thin = self.settings.thin_matmul_reads
            && run.reads_a_rows()
            && tensor::thin_rows(m, product.a.transposed) != 0;
        let packed_a = self.packed_a(run, zeroed_a.as_ref())?;
        let mut stacked_a = None;
        if self.stack_for(product, units) {
            stacked_a = self.stacked_twin(a).cloned();
            if stacked_a.is_none() {
                let a = zeroed_a.as_ref().unwrap_or(a);
                let work = tensor::stack_rows(&mut self.dram_state()?.alloc, a, units)?;
                stacked_a = Some(self.execute_on(work, units, budget)?);
            }
        }
        let streams = packed_a.is_some() || (mt == 1 && kt >= THIN_STREAM_K_TILES);
        Ok(Forms {
            stacked_a,
            packed_a,
            zeroed_b,
            zeroed_a,
            thin,
            streams,
        })
    }

    /// `A`'s one row over a long `K`, packed: every unit would read `A`'s `K / 32` tiles, an entry each,
    /// so it is packed `[K / 32, 32]` once, spread over the product's units, and each unit reads
    /// `K / 1024`. The packed row keeps `A`'s format, F32 or BF16 ([`tensor::pack_row`]). `None` for
    /// any other `A`.
    fn packed_a(
        &mut self,
        run: &Run<'_>,
        zeroed: Option<&DramTensor>,
    ) -> Result<Option<DramTensor>, TensorError> {
        let &Run {
            product,
            units,
            budget,
            ..
        } = run;
        let a = product.a.tensor;
        let ([m, ..], [_, kt, _]) = (product.mkn(), run.tiles());
        let packs = self.settings.packed_thin_a
            && m == 1
            && !product.a.transposed
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && run.reads_a_rows()
            && matches!(
                product.how.route,
                SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. }
            );
        if !packs {
            return Ok(None);
        }
        // The op that made `A` may have packed it already (`Session::set_packed_twins`).
        let twin = self.packed_twin(a).filter(|t| t.elem == a.elem).cloned();
        // A constant's (an operand the capture neither made nor wrote): packed once, outside the
        // capture, and kept as its twin, so no replay packs it again (`tensor::row_twins`).
        let twin = match twin {
            None if zeroed.is_none() => self.constant_twin(a, units, budget)?,
            t => t,
        };
        if let Some(t) = twin {
            if self.capture.is_some() {
                self.twins.note_read(&t);
            }
            return Ok(Some(t));
        }
        // On the product's own units: the rest stay out of the op (a unit that sits out ops
        // is free for other work, `docs/guide/matmul.md`).
        let work = tensor::pack_row(&mut self.dram_state()?.alloc, zeroed.unwrap_or(a), units)?;
        self.execute_on(work, units, budget).map(Some)
    }

    /// What the product reads of its `B` ahead of its own op: nothing outside a capture, before the
    /// capture's first weight-streaming product, or of a `B` the capture allocated or wrote in place,
    /// which may be written after the point a prefetch would read it from.
    fn product_ahead(&self, run: &Run<'_>, forms: &Forms) -> Ahead {
        let idle = self.settings.weight_prefetch && forms.packed_a.is_some();
        let busy = self.settings.busy_prefetch && forms.streams;
        let mut ahead = Ahead::default();
        let Some(c) = self.capture.as_ref().filter(|_| idle || busy) else {
            return ahead;
        };
        let Some((last, lens)) = &c.weight_anchor else {
            return ahead;
        };
        let b = forms.zeroed_b.as_ref().unwrap_or(run.product.b.tensor);
        let logged = self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged());
        let written = (c.written.iter().chain(logged)).any(|p| p.same_allocation(&b.placement));
        if (written && !probing_stale_b()) || tensor::probing_skip_weights() {
            return ahead;
        }
        if idle {
            let idle = self.idle_since_anchor(c, (*last, lens), run.units..self.units.len());
            ahead.anchors = vec![None; self.units.len()];
            for &(u, rel) in &idle {
                ahead.anchors[u] = Some(rel);
            }
            ahead.idle = idle.into_iter().map(|(u, _)| u).collect();
        }
        if busy {
            ahead.busy = (0..run.units)
                .map(|u| data_top_since(c, u, lens[u]))
                .collect();
            let own = |u: usize| match self.settings.prefetch_anchor {
                PrefetchAnchor::Last => lens[u],
                _ => (c.unit_anchors.get(u).copied().flatten())
                    .map_or(lens[u], |(_, len)| len.min(lens[u])),
            };
            ahead.busy_anchors = Some(BusyAnchors {
                last: lens.clone(),
                own: (0..self.units.len()).map(own).collect(),
            });
        }
        ahead
    }

    /// Those of `units` that ran nothing since their anchor -- the last weight-streaming product
    /// (`last`: its barrier, and each unit's stream length after it), or the last they took part in
    /// ([`PrefetchAnchor`]) -- each with the barrier it waits for: as many as may read ahead.
    fn idle_since_anchor(
        &self,
        c: &crate::trace::Capture,
        last: (u32, &[usize]),
        units: Range<usize>,
    ) -> Vec<(usize, u32)> {
        let mode = self.settings.prefetch_anchor;
        let anchor = |u: usize| match mode {
            PrefetchAnchor::Last => Some((last.0, last.1[u])),
            _ => c.unit_anchors.get(u).copied().flatten(),
        };
        let mut idle: Vec<(usize, u32)> = units
            .filter(|&u| mode == PrefetchAnchor::Last || c.units[u].probe_entries == 0)
            .filter_map(|u| {
                let (rel, len) = anchor(u)?;
                (c.units[u].stream.len() == len).then_some((u, rel))
            })
            .collect();
        if mode == PrefetchAnchor::OwnOldest {
            // Relative targets grow through a capture: the oldest anchor first.
            idle.sort_by_key(|&(u, rel)| (rel, u));
        }
        let most = (self.settings.prefetch_units).max(self.settings.stream_prefetch_units);
        idle.truncate(most);
        idle
    }

    /// Each unit's stream length in the open capture; none without one.
    fn stream_lengths(&self) -> Vec<usize> {
        self.capture.as_ref().map_or(Vec::new(), |c| {
            c.units.iter().map(|u| u.stream.len()).collect()
        })
    }

    /// The product run as a weight stream of `shape` ([`crate::matmul::weight_stream`]).
    fn run_streamed(
        &mut self,
        run: &Run<'_>,
        forms: &Forms,
        shape: Shape,
    ) -> Result<DramTensor, TensorError> {
        let built = self.mark();
        let tiles = self.unit_tiles(run.units);
        let product = Streamed {
            a: forms.zeroed_a.as_ref().unwrap_or(run.product.a.tensor),
            b: forms.zeroed_b.as_ref().unwrap_or(run.product.b.tensor),
            shape,
            feed: Feed::Stream,
            fidelity: run.product.how.fidelity,
            out: run.to.of,
        };
        let work = product.work(&mut self.dram_state()?.alloc, &tiles, run.to.into)?;
        self.stage(HostStage::Build, built);
        self.writing_arena(|s| s.execute_on(work, run.units, run.budget))
    }

    /// The product run as jobs dealt over its units ([`tensor::matmul_dram`]), and whether they wrote
    /// its row into `twin` too.
    fn run_dealt(
        &mut self,
        run: &Run<'_>,
        forms: &Forms,
        ahead: Ahead,
        twin: Option<&DramTensor>,
    ) -> Result<(DramTensor, bool), TensorError> {
        let &Run {
            product: Product { a, b, how },
            to,
            out,
            units,
            budget,
        } = run;
        let block_stream = match self.settings.block_stream {
            tensor::BlockStream::Measured if !self.measures_blocks() => tensor::BlockStream::Auto,
            mode => mode,
        };
        let tiles = self.reuse_tiles(units);
        // The in-span columns over the prefetching units too, evenly ([`Session::set_even_deal`])
        // or by a development probe's weights.
        let deal = tensor::probing_deal().or_else(|| self.settings.even_deal.then(Vec::new));
        let built = self.mark();
        let product = Product {
            a: Operand::new(forms.zeroed_a.as_ref().unwrap_or(a.tensor), a.transposed),
            b: Operand::new(forms.zeroed_b.as_ref().unwrap_or(b.tensor), b.transposed),
            how,
        };
        let on = tensor::ProductJobs {
            units,
            pipeline: self.settings.pipeline,
            max_k_tiles: self.settings.matmul_k_block_limit,
            reads: tensor::Reads {
                thin: forms.thin,
                resident_a: self.settings.resident_matmul_a,
                unpack_b: self.settings.unpack_transposed_b,
                packed_a: forms.packed_a.as_ref(),
                stacked_a: forms.stacked_a.as_ref(),
                stream_k: self.settings.streamed_k,
                stream_prefetch: self.settings.stream_prefetch,
                prefetch_units: [
                    self.settings.prefetch_units,
                    self.settings.stream_prefetch_units,
                ],
                block_stream,
                reuse: self.settings.reuse,
                out,
            },
            prefetch: &ahead.idle,
            spread: self.units.len(),
            busy: &ahead.busy,
            tiles: &tiles,
            deal: deal.as_deref(),
            into: to.into,
        };
        let (mut work, dealt) = tensor::matmul_dram(&mut self.dram_state()?.alloc, product, on)?;
        self.stage(HostStage::Build, built);
        if let Some((whole, runs)) = to.runs {
            let sent = tensor::scatter_one_row_into_runs(&mut work.jobs, &work.out, whole, runs);
            if let Err(e) = sent {
                let _ = self.free(work.out);
                return Err(e);
            }
        }
        let mut twinned = false;
        if let Some(twin) = twin {
            twinned = tensor::twin_one_row_scatters(&mut work.jobs, &work.out, twin);
            if twinned {
                work.desc = work.desc.writing(twin);
            }
        }
        // A dense form of the result asked for ([`Session::matmul_dram_half_dense`]):
        // each tile's rows packed by the job that wrote the tile, so on its unit.
        let dense = to.dense.map(|d| {
            let target = to.into.cloned().unwrap_or_else(|| work.out.alias());
            let writers = tensor::tile_writers(&work.jobs, &target);
            (d.alias(), target, writers, work.jobs.len())
        });
        let anchors = dealt.map_or(Vec::new(), |_| ahead.anchors);
        self.read_ahead.begin(anchors, ahead.busy_anchors);
        let spread = dealt.unwrap_or(units);
        let made = self.execute_on(work, spread, budget);
        self.read_ahead.end();
        let c = made?;
        if let Some((d, target, writers, jobs)) = dense {
            match self.rows_to_dense_dealt(&target, &d, writers.as_deref(), jobs, spread) {
                Ok(dealt) => self.last_dense_dealt = Some(dealt),
                Err(e) => {
                    let _ = self.free(c);
                    return Err(e);
                }
            }
        }
        Ok((c, twinned))
    }

    /// The product just queued is the next weight-streaming one's anchor: a unit idle after it can read
    /// ahead for that one. It is also the own anchor of each unit whose stream grew in it (a job, a list
    /// read ahead) from its length `before`, and of each unit that has none yet.
    fn anchor_weights(&mut self, run: &Run<'_>, forms: &Forms, before: &[usize]) {
        let lens = self.stream_lengths();
        let arrivals = self.barriers.arrivals;
        let Some(c) = self.capture.as_mut() else {
            return;
        };
        let rel = arrivals.wrapping_sub(c.barriers_base);
        c.unit_anchors.resize(lens.len(), None);
        for (u, (&len, own)) in lens.iter().zip(&mut c.unit_anchors).enumerate() {
            if own.is_none() || before.get(u).is_some_and(|&b| len > b) {
                *own = Some((rel, len));
            }
        }
        // Only a one-row product's weights stream on the units past its own, which the ops
        // after it then leave alone (`Session::spread_for`).
        c.weight_units = match forms.packed_a {
            Some(_) => run.units,
            None => lens.len(),
        };
        c.weight_anchor = Some((rel, lens));
    }
}

/// The highest `DATA` address the ops of `c` planned on unit `u` from `since` on in its stream, if every
/// one of them is known.
fn data_top_since(c: &crate::trace::Capture, u: usize, since: usize) -> Option<u64> {
    c.ops
        .iter()
        .filter(|op| {
            let r = &op.entries[u];
            r.start < r.end && r.start >= since
        })
        .try_fold(tt_isa::l1::DATA.base, |top, op| {
            (op.l1_top != 0).then(|| top.max(op.l1_top))
        })
}
