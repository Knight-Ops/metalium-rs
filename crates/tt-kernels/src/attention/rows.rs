//! Attention for a few query rows a head, one job a head or several: a decode step's.

use tt_isa::dm::record::{GatherFlags, GatherWord};
use tt_isa::dm::{words, TILE_DATA};

use super::kernels::{kernels, JobOf};
use super::plan::{
    deal, fits_with, gather_entries, items_per_job, job_units, kv_format, kv_route, plan_slots,
    Slots,
};
use super::probe::{PROBE_HEADS_A_JOB, PROBE_SKIP_GATHERS, PROBE_SKIP_MASK, PROBE_STAGES};
use super::{shape_error, Item, Operands, Rows, Sinks, Softmax};
use crate::job::{
    face_row, push_block, read_face_row, read_tiles, slot, write_face_row, Entry, GatherB,
    ListNames,
};
use crate::matmul::{Arithmetic, SrcRoute};
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Job, Result, Step, Work};

/// Where [`attention_rows`]' jobs run and its result goes.
#[derive(Copy, Clone)]
pub struct RowsJobs<'a> {
    pub units: usize,
    /// BF16 keys may be transposed by the unpacker (`Session::set_unpack_transposed_b`).
    pub unpack_b: bool,
    /// For a result of one row (`[cols / 32, 32]`): receives the row packed
    /// (`tensor::pack_row`'s layout), as an element-wise op's packed twin.
    pub twin: Option<&'a DramTensor>,
    /// The result is written here (a tensor the caller holds, of `place.out`'s dims, F32), with no
    /// twin: only the items' output rows, the rest left as it is. Tensor parallelism runs each
    /// card's key/value heads into its columns of one whole-width context this way
    /// (`docs/guide/multi-card.md`). The work's `out` then owns none of its slots.
    pub into: Option<&'a DramTensor>,
}

/// `softmax(scale q_i K_i^T, masked) V_i` for each key/value head `i` of `items`, as one op:
/// `q_i` is `[m, d]`, `K_i` `[l, d]`, `V_i` `[l, dv]`, `mask` the `[1, l]` positions not
/// attended (`true`), the same for every row. The result is `place.out`, each head's output rows
/// where `place` puts them ([`Placement`]; [`Placement::stacked`] makes the `[1, items.len() m dv]`
/// row, the `[items.len() m, dv]` stack of the heads' rows in row-major order, which is the row a
/// projection after attention reads); its padding is undefined.
///
/// The placement moves bytes only: each head's query rows are read into rows `0..m` of its `A`
/// slots, and its output rows written from rows `0..m` of its result, wherever they lie, so every
/// placement computes the same bits.
///
/// The heads are dealt in jobs for `units` units: one job a unit, each of up to
/// [`items_per_job`] heads in order, more jobs where a unit's heads would not fit one.
///
/// Refused unless [`fits_as`] holds for every head, and for F32 queries on the TF32 route. The keys
/// and values are F32, or BF16 (a BF16 KV cache) read as they lie: their products those of the
/// widened keys and values, bit for bit (`SrcRoute::Edges`), the keys' transpose the unpacker's
/// (`unpack_b` must be on).
///
/// [`fits_as`]: super::fits_as
pub fn attention_rows(alloc: &mut DramAlloc, asked: &Rows<'_>, on: RowsJobs<'_>) -> Result<Work> {
    let Rows {
        of: Operands { q, k, v, mask },
        items,
        dims: [m, d, l, dv],
        sinks,
        ..
    } = *asked;
    let reads = reads_of(asked, on.unpack_b)?;
    outputs_fit(asked)?;
    let out = result(alloc, asked, on)?;
    let runs = asked.runs();
    let l = l / runs;
    // Each run of positions (`probe_split`) of each head, dealt in jobs of up to `per_job` heads:
    // one a unit while there is a head for each, more if a unit's would not fit one job.
    let heads: Vec<(usize, Item)> = (0..runs)
        .flat_map(|run| {
            items.iter().enumerate().map(move |(i, item)| {
                (
                    i,
                    Item {
                        k: [item.k[0] + run * l, item.k[1]],
                        v: [item.v[0] + run * l, item.v[1]],
                        ..*item
                    },
                )
            })
        })
        .collect();
    let per_job = if runs > 1 || sinks.is_some() {
        1
    } else {
        let cap = PROBE_HEADS_A_JOB.load(std::sync::atomic::Ordering::Relaxed);
        let fits = items_per_job([m, d, l, dv], k.elem).max(1);
        if cap == 0 {
            fits
        } else {
            fits.min(cap)
        }
    };
    let deal = deal(heads.len(), on.units, per_job);
    // Job `j` runs on unit `j % spread`, its jobs in order: the first `spread` are each unit's
    // first, and only they read the mask. A unit's later jobs find it in the same slot (the
    // arena's base, `plan_slots`), which no job writes: the same bytes in the same place, so
    // the same bits, and `nt` tiles a unit rather than a job (attention's read rate,
    // `docs/guide/attention.md`: ~40 MB a layer at batch 32's Step(512)).
    let spread = job_units(on.units, deal.len());
    let mut jobs = Vec::with_capacity(deal.len());
    for (j, job) in deal.into_iter().enumerate() {
        let heads: Vec<(usize, Item)> = job.iter().map(|&h| heads[h]).collect();
        jobs.push(reads.job(&heads, l, j < spread, &out, on.twin)?);
    }
    Ok(Work {
        desc: crate::graph::OpDesc::new(
            "attention_rows",
            [q, k, v, mask]
                .into_iter()
                .chain(sinks.iter().flat_map(|x| [x.bias, x.sink])),
            [&out].into_iter().chain(on.twin),
        ),
        out,
        jobs,
    })
}

/// How the jobs of `asked` read it, or why they cannot.
fn reads_of<'a>(asked: &'a Rows<'a>, unpack_b: bool) -> Result<JobsOf<'a>> {
    let Rows {
        of: Operands { q, k, v, mask },
        items,
        place,
        dims: [_, _, l, _],
        how: Arithmetic { route, .. },
        sinks,
        ..
    } = *asked;
    q.expect("attention rows' queries", Elem::F32)?;
    let softmax = match sinks {
        None => Softmax::Clamped,
        Some(x) => {
            x.bias.expect("attention rows' bias", Elem::F32)?;
            x.sink.expect("attention rows' sink logits", Elem::F32)?;
            if [x.bias.rows, x.bias.cols] != [q.rows, l]
                || ![[q.rows, 1], [1, q.rows]].contains(&[x.sink.rows, x.sink.cols])
            {
                return Err(shape_error(format!(
                    "a [{}, {}] bias and [{}, {}] sinks for [{}, {}] queries over {l} positions",
                    x.bias.rows, x.bias.cols, x.sink.rows, x.sink.cols, q.rows, q.cols
                )));
            }
            // The bias's and sinks' rows are the queries' rows: each head's rows down `q`, from
            // its column 0.
            if place.q_step != [1, 0] || items.iter().any(|item| item.q[1] != 0) {
                return Err(shape_error(format!(
                    "a bias and sinks for query rows a step of {:?} apart",
                    place.q_step
                )));
            }
            Softmax::BiasSink
        }
    };
    v.expect("attention rows' values", k.elem)?;
    mask.expect("attention rows' mask", Elem::Bool)?;
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let route = kv_route(k.elem)
        .ok_or_else(|| shape_error(format!("keys and values of {:?}: F32 or BF16", k.elem)))?;
    // The mover transposes FP32 datums alone: BF16 keys are transposed by the unpacker.
    if route.packed_b().is_some() && !unpack_b {
        return Err(shape_error(
            "BF16 keys are read transposed by the unpacker, which is off",
        ));
    }
    let b_format = kv_format(route).map_err(shape_error)?;
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    if (mask.rows, mask.cols) != (1, l) {
        return Err(shape_error(format!(
            "a [{}, {}] mask for {l} positions",
            mask.rows, mask.cols
        )));
    }
    Ok(JobsOf {
        asked,
        softmax,
        route,
        unpack_b,
        b_format,
    })
}

/// Row `r` of rows from `at`, a `step` apart.
fn row_at(at: [usize; 2], step: [usize; 2], r: usize) -> [usize; 2] {
    [at[0] + r * step[0], at[1] + r * step[1]]
}

/// Every output row inside the result, on whole tiles of columns, and no two overlapping: the jobs
/// write them concurrently.
fn outputs_fit(asked: &Rows<'_>) -> Result<()> {
    let [m, _, _, dv] = asked.dims;
    let [out_rows, out_cols] = asked.place.out;
    let mut written: Vec<[usize; 2]> = asked
        .items
        .iter()
        .flat_map(|item| (0..m).map(move |r| row_at(item.o, asked.place.o_step, r)))
        .collect();
    written.sort_unstable();
    if let Some([or, oc]) = written
        .iter()
        .copied()
        .find(|&[or, oc]| or >= out_rows || oc % 32 != 0 || oc + dv > out_cols)
    {
        return Err(shape_error(format!(
            "an output row at [{or}, {oc}] of [{out_rows}, {out_cols}]"
        )));
    }
    if let Some(w) = written
        .windows(2)
        .find(|w| w[0][0] == w[1][0] && w[0][1] + dv > w[1][1])
    {
        return Err(shape_error(format!(
            "output rows at {:?} and {:?} overlap",
            w[0], w[1]
        )));
    }
    Ok(())
}

/// The tensor the jobs write: a new one, or the one [`RowsJobs::into`] names.
fn result(alloc: &mut DramAlloc, asked: &Rows<'_>, on: RowsJobs<'_>) -> Result<DramTensor> {
    let [out_rows, out_cols] = asked.place.out;
    let twin = on.twin;
    let out = match on.into {
        Some(t) => {
            if [t.rows, t.cols] != [out_rows, out_cols] || t.elem != Elem::F32 || twin.is_some() {
                return Err(shape_error(format!(
                    "attention rows' [{out_rows}, {out_cols}] F32 result into a [{}, {}] {:?} \
                     tensor{}",
                    t.rows,
                    t.cols,
                    t.elem,
                    if twin.is_some() { " with a twin" } else { "" }
                )));
            }
            t.alias()
        }
        None => DramTensor::alloc(alloc, out_rows, out_cols)?,
    };
    if let Some(t) = twin {
        if out_rows != 1 || (t.rows, t.cols) != (out_cols / 32, 32) {
            return Err(shape_error(format!(
                "a twin [{}, {}] for a result of [{out_rows}, {out_cols}]",
                t.rows, t.cols
            )));
        }
    }
    Ok(out)
}

/// What the jobs of one [`attention_rows`] share.
struct JobsOf<'a> {
    asked: &'a Rows<'a>,
    softmax: Softmax,
    /// The products' over the keys and values as they lie, and its `GATHER` format flag.
    route: SrcRoute,
    b_format: GatherWord,
    unpack_b: bool,
}

impl JobsOf<'_> {
    /// The job of `heads` (each with its place in the op's items) over `l` positions, writing their rows
    /// of `out`, and of its packed `twin`. `first`: its unit's first job, which reads the mask.
    fn job(
        &self,
        heads: &[(usize, Item)],
        l: usize,
        first: bool,
        out: &DramTensor,
        twin: Option<&DramTensor>,
    ) -> Result<Job> {
        let &JobsOf {
            asked,
            softmax,
            route,
            unpack_b,
            b_format,
        } = self;
        let Rows {
            of: Operands { q, k, v, mask },
            dims: [m, d, _, dv],
            ..
        } = *asked;
        let tiles @ [kt, nt, dvt] = [d / 32, l / 32, dv / 32];
        let g = heads.len();
        let at = plan_slots(tiles, g, route.b_slot(), softmax)
            .ok_or_else(|| shape_error("the job does not fit L1"))?;
        let steps = kernels(JobOf {
            tiles,
            heads: g,
            rows: m,
            scale: asked.scale.into(),
            how: Arithmetic {
                route,
                fidelity: asked.how.fidelity,
            },
            unpack_b,
            softmax,
        })?;
        let rq = q.tensor_ref().encode();
        let mut gather = Vec::with_capacity(gather_entries(g, m, kt));
        let mut values = Vec::with_capacity(5 * g);
        let mut writes = Vec::with_capacity(4 * m * dvt * g);
        for (p, &(i, item)) in heads.iter().enumerate() {
            let rows = self.query_rows(i, &item, l)?;
            let rk = block_ref(k, item.k, [l, d], "a head's keys")?;
            let rv = block_ref(v, item.v, [l, dv], "a head's values")?;
            let q_at = slot(at.q, p * kt);
            // The head's query rows into rows `0..m` of its `A` slots, two 64-byte face rows
            // a row and `K` tile, wherever they sit in `q`: every head then computes only its
            // own rows (a product's output row is its `A` row's alone).
            for (r, &[qr, qc]) in rows.iter().enumerate() {
                for kk in 0..kt {
                    let src = q.tile(qr / 32, qc / 32 + kk);
                    for half in 0..2 {
                        let to = slot(q_at, kk) + face_row(r, half);
                        gather.push(read_face_row(src, [qr % 32, half], r + kk, to));
                    }
                }
            }
            if let Some(x) = asked.sinks {
                gather_sinks(&mut gather, x, &rows, nt, &at);
            }
            // The keys: `B` of the first product, its `A` already in L1. The reference of `A` is the
            // queries' (FP32), which agrees with `A`'s slot where the keys' (BF16) would not.
            let mut transposed = GatherFlags::B_TRANSPOSED;
            transposed.set(GatherFlags::B_UNPACK_TRANSPOSE, unpack_b);
            let keys = GatherB {
                a: q_at,
                b: at.k + (p * kt * nt) as u64 * route.b_slot(),
                inner: kt,
                cols: nt,
                word: b_format.with(transposed),
            };
            gather.extend(keys.record(rq, rk.encode()));
            // The values: `B` of the last product, its `A` (`P`) already in L1.
            let its_values = GatherB {
                a: slot(at.t, p * nt),
                b: at.v + (p * nt * dvt) as u64 * route.b_slot(),
                inner: nt,
                cols: dvt,
                word: b_format,
            };
            values.extend(its_values.record(rq, rv.encode()));
            self.write_rows(&mut writes, &item, slot(at.o, p * dvt), out, twin);
        }
        // The mask, the same row for every head, once a unit: in its first job, between the
        // keys and the values, where a job of one head has always read it.
        if first && !PROBE_SKIP_MASK.load(std::sync::atomic::Ordering::Relaxed) {
            gather.extend(read_tiles(mask, [0, 0], [1, l], at.mask, "a mask")?);
        }
        gather.extend(values);
        if PROBE_SKIP_GATHERS.load(std::sync::atomic::Ordering::Relaxed) {
            gather.clear();
        }
        let stages = PROBE_STAGES.load(std::sync::atomic::Ordering::Relaxed);
        let steps: Vec<&Step> = steps
            .iter()
            .enumerate()
            .filter(|(s, _)| stages >> s & 1 != 0)
            .map(|(_, k)| k)
            .collect();
        let mut job = Job::new();
        push_block(&mut job, LISTS, gather, steps.into_iter().cloned(), writes);
        crate::tensor::share_semaphore_init(&mut job);
        Ok(job)
    }

    /// Where the rows of item `i`'s queries lie, each on its own: any row of its tile.
    fn query_rows(&self, i: usize, item: &Item, l: usize) -> Result<Vec<[usize; 2]>> {
        let Rows {
            of: Operands { q, k, .. },
            place,
            dims: [m, d, _, dv],
            ..
        } = *self.asked;
        let rows: Vec<[usize; 2]> = (0..m).map(|r| row_at(item.q, place.q_step, r)).collect();
        let inside = |&[qr, qc]: &[usize; 2]| qr < q.rows && qc % 32 == 0 && qc + d <= q.cols;
        if !fits_with([m, d, l, dv], 0, k.elem, self.softmax) || !rows.iter().all(inside) {
            return Err(shape_error(format!(
                "head {i}'s [{m}, {d}] query rows at {:?} (a step of {:?}) of [{}, {}]",
                item.q, place.q_step, q.rows, q.cols
            )));
        }
        Ok(rows)
    }

    /// Each of a head's rows, from its output's slots at `from`, into its place in the result: row `or`,
    /// tile column `oc / 32 + j`, two 64-byte face rows a tile; and into the twin of a one-row result, if
    /// there is one, as `tensor::pack_row` lays the row out (tile `kk`'s data row its row `kk`).
    fn write_rows(
        &self,
        writes: &mut Vec<Entry>,
        item: &Item,
        from: u64,
        out: &DramTensor,
        twin: Option<&DramTensor>,
    ) {
        let [m, _, _, dv] = self.asked.dims;
        for r in 0..m {
            let [or, oc] = row_at(item.o, self.asked.place.o_step, r);
            for j in 0..dv / 32 {
                let kk = oc / 32 + j;
                let twin = twin.map(|t| (t.tile(kk / 32, 0), kk % 32));
                for (tile, row) in [(out.tile(or / 32, kk), or % 32)].into_iter().chain(twin) {
                    for half in 0..2 {
                        let from = slot(from, j) + face_row(r, half);
                        writes.push(write_face_row(from, tile, [row, half]));
                    }
                }
            }
        }
    }
}

const LISTS: ListNames = ListNames {
    reads: "attention rows gather",
    writes: "attention rows scatter",
};

/// A bias and sinks (one head a job): the head's rows of each, as its query rows (rows `0..m` of their
/// slots, two 64-byte face rows a row and tile; the sinks' column 0 is the left face).
fn gather_sinks(gather: &mut Vec<Entry>, x: Sinks<'_>, rows: &[[usize; 2]], nt: usize, at: &Slots) {
    let as_row = x.sink.rows == 1 && x.bias.rows > 1;
    for (r, &[qr, _]) in rows.iter().enumerate() {
        for j in 0..nt {
            for half in 0..2 {
                let to = slot(at.bias, j) + face_row(r, half);
                let tile = x.bias.tile(qr / 32, j);
                gather.push(read_face_row(tile, [qr % 32, half], r + half, to));
            }
        }
        if !as_row {
            let to = at.sink + face_row(r, 0);
            let tile = x.sink.tile(qr / 32, 0);
            gather.push(read_face_row(tile, [qr % 32, 0], r, to));
            continue;
        }
        // A row: the 64-byte face row holding column `qr` into `lt` (free until
        // the comparison), then that word into column 0 of row `r`.
        let c = qr % 32;
        let staged = at.lt + TILE_DATA + r as u64 * 64;
        let tile = x.sink.tile(0, qr / 32);
        gather.push(read_face_row(tile, [0, c / 16], r, staged));
        gather.push(
            words::L1Copy {
                op: words::CopyOp::Words,
                src: staged as u32 + c as u32 % 16 * 4,
                dst: (at.sink + face_row(r, 0)) as u32,
                count: 1,
                src_stride: 4,
                dst_stride: 4,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(),
        );
    }
}
