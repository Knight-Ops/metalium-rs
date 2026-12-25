//! The Gated DeltaNet's delta rule chunkwise: the in-order part of its WY form, a 32-row block at a
//! time, as one op (`docs/learnings/prefill-prior-art.md`, section 1). Each value head's recurrent state
//! is read into L1 once, carried through every block of the chunk there, and written back once, as
//! [`crate::delta_rule`] carries it through tokens.
//!
//! Everything of the WY form that does not read the state is computed beforehand, wide, for every
//! head and block at once (`tt_models::qwen35::delta_wy_wide`). For value head `h` and block
//! `b` it hands this op, all F32 and whole tiles:
//! - `A` (`[32, 32]`): `strictly_lower(beta K K^T exp(G_i - G_j))`, what lies on and above the
//!   diagonal not read;
//! - `W`'s and `U`'s right-hand sides (`[32, kd]` and `[32, vd]`): `beta K exp(G)` and `beta V`;
//! - `Qg` (`[32, kd]`): `Q exp(G)`;
//! - `P` (`[32, 32]`): `lower_incl(Q K^T exp(G_i - G_j))`;
//! - `Kd^T` (`[kd, 32]`): `(K exp(G_last - G))^T`;
//! - `gamma`: `exp(G_last)`, down column 0 of a tile (its other columns are not read).
//!
//! The op then runs, for each block in order, with the state `S` (`[kd, vd]`) in L1:
//!
//! 0. `(I + A) [W | U] = [beta K exp(G) | beta V]` solved (forward substitution on the SFPU);
//! 1. `WS = W S` (a product);
//! 2. `V' = U - WS` (the SFPU's `SUB`);
//! 3. `O = Qg S + P V'` (one product accumulating both, `K` = `kd / 32 + 1` tile pairs);
//! 4. `S2 = gamma S` (`MUL`, `gamma` a column broadcast, as [`crate::delta_rule`]'s decay);
//! 5. `D = Kd^T V'` (a product of `K` = 1 tile);
//! 6. `S = S2 + D` (`ADD`).
//!
//! Every read is a run of whole tiles, every product [`matmul::matmul_kernel_with`] on the route
//! and fidelity the session's products take, every element-wise step the SFPU kind
//! ([`crate::sfpu::ops::code_for_rows`]) the composition uses. A block's outputs go to whole
//! tiles where its item says (a head-major `[vh rows, vd]` tensor: head `h`'s block `b` at row
//! `h rows + b 32`). A job is one head: its state, its blocks' reads, seven kernels a block,
//! its output tiles, and its state written back where `s_out` says (`s` itself, in place, a state
//! the open capture owns, or another tensor of its shape).
//!
//! **The solve** ([`crate::sfpu::solve`]) is in FP32: no `T = (I + A)^-1`, no product with it,
//! nothing on the Matrix Unit. It writes the slots the other six kernels read `W` and `U` from. Its
//! arithmetic is `SFPMAD`'s, each row's terms in ascending order. A job may be a slice of a head's value columns: the state's `vd` columns never
//! mix (`V'`, `U`, the outputs and the state are each column for column), so a job of columns
//! `c .. c + vd` of `[kd, VD]` states reads its state's, `U`'s and writes the outputs' and the
//! state's columns there, and solves all of `W` (every slice needs it) beside its `U` columns.
//!
//! Special values: a subnormal operand or result of the solve is a signed zero, as everywhere on
//! the SFPU. An infinity or NaN in a right-hand side reaches the block's later rows through every
//! term, `0 inf` included, and from there the state, as it does through the token op's own
//! recurrence (`step400_unit_lower_solve`, `sfpu::solve`'s tests).

use std::sync::Arc;

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::Broadcast;
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// The rows of a block: one tile.
pub const BLOCK: usize = 32;

/// One block's operands of one value head, each the first element of its whole-tile block: `a`
/// and `p` `[32, 32]`, the right-hand sides `w` (`beta K exp(G)`, `[32, kd]`) and `u` (`beta V`,
/// `[32, vd]`), `qg` `[32, kd]`, `kdt` `[kd, 32]`, `gamma` `[32, 1]` (its value down the column),
/// and `o` where its `[32, vd]` outputs go.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub a: [usize; 2],
    pub w: [usize; 2],
    pub u: [usize; 2],
    pub qg: [usize; 2],
    pub p: [usize; 2],
    pub kdt: [usize; 2],
    pub gamma: [usize; 2],
    pub o: [usize; 2],
}

/// One value head: `s` the first element of its `[kd, vd]` state (whole tiles, in `s` and in
/// `s_out`), and its blocks in order. A chunk's padding rows are rows whose write strength and log
/// decay were 0 in the wide part: zero rows of `A`, the right-hand sides and `Kd^T`'s columns, which leave the state
/// as it was.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Item {
    pub s: [usize; 2],
    pub blocks: Vec<Block>,
}

/// A job's tile slots in the data arena.
#[derive(Copy, Clone, Debug)]
struct Slots {
    /// The state as read, then as written (`kt vt` each), the decayed state, and `Kd^T V'`.
    s: u64,
    s2: u64,
    outer: u64,
    /// A block's `W`, `Qg` (`kt` each, a row of tiles), `Kd^T` (`kt`, a column of tiles), `U`
    /// (`vt`, right after `W`'s, so a solve writes both as one run), `P` and `gamma` (one each).
    w: u64,
    qg: u64,
    kdt: u64,
    u: u64,
    p: u64,
    gamma: u64,
    /// `W S`, `V'` and the outputs (`vt` each).
    ws: u64,
    vp: u64,
    o: u64,
    /// The right-hand sides (`kt + vt`, `W`'s then `U`'s) and `A`.
    r: u64,
    a: u64,
}

/// A job's tiles for a `[kt, vt]`-tile state.
fn tiles_needed([kt, vt]: [usize; 2]) -> usize {
    3 * kt * vt + 4 * kt + 5 * vt + 3
}

fn plan_slots([kt, vt]: [usize; 2]) -> Option<Slots> {
    let arena = crate::l1::arena();
    if kt == 0 || vt == 0 || tiles_needed([kt, vt]) as u64 * TILE_SLOT > arena.len() {
        return None;
    }
    let mut at = arena.base;
    let mut take = |n: usize| {
        let here = at;
        at += n as u64 * TILE_SLOT;
        here
    };
    let (s, s2, outer) = (take(kt * vt), take(kt * vt), take(kt * vt));
    let w = take(kt + vt);
    Some(Slots {
        s,
        s2,
        outer,
        w,
        u: w + (kt as u64) * TILE_SLOT,
        qg: take(kt),
        kdt: take(kt),
        p: take(1),
        gamma: take(1),
        ws: take(vt),
        vp: take(vt),
        o: take(vt),
        r: take(kt + vt),
        a: take(1),
    })
}

fn slot(base: u64, n: usize) -> u64 {
    base + n as u64 * TILE_SLOT
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("delta rule blocks: {what}"))
}

/// Whether [`delta_blocks`] takes a state of `[kd, vd]` (`vd` a job's columns): whole tiles, a
/// job's slots inside the data arena, and each kernel's plan placed.
pub fn fits([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    kd > 0
        && vd > 0
        && kd % 32 == 0
        && vd % 32 == 0
        && plan_slots([kt, vt]).is_some()
        && sk::plan_layout(kt * vt, sk::Operands::Binary).is_ok()
        && sk::plan_layout(kt + vt, sk::Operands::Binary).is_ok()
        && matmul::plan_layout_in([1, kt + 1, vt], L1Format::Fp32, Staging::Slots).is_ok()
        && matmul::plan_layout_in([kt, 1, vt], L1Format::Fp32, Staging::Slots).is_ok()
}

/// A job's kernels, memoised: they name only L1 addresses, so every head of every call with the
/// same tiles, route and fidelity shares them.
fn kernels(tiles: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], SrcRoute, Fidelity, u64, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let probe = crate::sfpu::solve::probing();
    let key = (tiles, route, fidelity, crate::l1::arena().end, probe);
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_kernels(tiles, route, fidelity);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

fn build_kernels([kt, vt]: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Vec<Step>> {
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    // The job's slots, up to its last: what the op reaches in `DATA` (as `delta_rule` notes its
    // own, so a busy unit's weight prefetch lands above them).
    crate::l1::note_planned_top(
        crate::l1::arena().base + tiles_needed([kt, vt]) as u64 * TILE_SLOT,
    );
    let fmts = route.src_formats();
    let matmul_step = |outputs: Vec<OutputTile>, shape: [usize; 3]| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, mop) = matmul::matmul_kernel_with(
            &outputs,
            layout.sems,
            fmts,
            fidelity,
            false,
            false,
            LiveRows::All,
        );
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new(mop),
            loops: Default::default(),
            half: None,
        })
    };
    // An element-wise kind over `tiles` whole tiles: `a`, then `b` (one column tile held once
    // where `bcast` is `Col`).
    let sfpu_on = |kind: u32, bcast: Broadcast, tiles: usize, a: u64, b: u64, out: u64| {
        let (operands, code) = crate::sfpu::ops::code_for_rows(kind, [0.0, 0.0], bcast, 32)
            .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
        let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
        let layout = sk::Layout {
            tiles,
            a_at: a,
            b_at: Some(b),
            b_once: bcast == Broadcast::Col,
            b_per: None,
            c_at: None,
            out_at: out,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, operands, &code);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    // A row of `kt` tiles at `row` times the state, tile column `j`: its `K` pairs in order.
    let row_by_state = |row: u64, j: usize| -> Vec<(u64, u64)> {
        (0..kt)
            .map(|kk| (slot(row, kk), slot(at.s, kk * vt + j)))
            .collect()
    };
    let ws: Vec<OutputTile> = (0..vt)
        .map(|j| OutputTile {
            pairs: row_by_state(at.w, j),
            out: slot(at.ws, j) + TILE_DATA,
        })
        .collect();
    let ws = matmul_step(ws, [1, kt, vt])?;
    let sub = sfpu_on(crate::kind::SUB, Broadcast::None, vt, at.u, at.ws, at.vp)?;
    // `Qg S`, then `P V'` into the same accumulation.
    let o: Vec<OutputTile> = (0..vt)
        .map(|j| {
            let mut pairs = row_by_state(at.qg, j);
            pairs.push((at.p, slot(at.vp, j)));
            OutputTile {
                pairs,
                out: slot(at.o, j) + TILE_DATA,
            }
        })
        .collect();
    let o = matmul_step(o, [1, kt + 1, vt])?;
    let decay = sfpu_on(
        crate::kind::MUL,
        Broadcast::Col,
        kt * vt,
        at.s,
        at.gamma,
        at.s2,
    )?;
    // `Kd^T V'`: output tile `(r, j)` the tile `r` of `Kd^T` by tile `j` of `V'`, `K` = 1.
    let outer: Vec<OutputTile> = (0..kt)
        .flat_map(|r| {
            (0..vt).map(move |j| OutputTile {
                pairs: vec![(slot(at.kdt, r), slot(at.vp, j))],
                out: slot(at.outer, r * vt + j) + TILE_DATA,
            })
        })
        .collect();
    let outer = matmul_step(outer, [kt, 1, vt])?;
    let add = sfpu_on(
        crate::kind::ADD,
        Broadcast::None,
        kt * vt,
        at.s2,
        at.outer,
        at.s,
    )?;
    // `(I + A) [W | U] = R`: each of the `kt + vt` right-hand side tiles solved against the one
    // `A` tile, into `W`'s and `U`'s slots (one run).
    let tiles = kt + vt;
    let planned = sk::plan_layout(tiles, sk::Operands::Binary).map_err(shape_error)?;
    let layout = sk::Layout {
        tiles,
        a_at: at.r,
        b_at: Some(at.a),
        b_once: true,
        b_per: None,
        c_at: None,
        out_at: at.w,
        sems: planned.sems,
        init: planned.init,
    };
    let code = crate::code::Code::plain(crate::sfpu::solve::program());
    let (roles, loops) = sk::roles_code(&layout, sk::Operands::Binary, &code);
    let solve = Step::Kernel {
        roles: Arc::new(roles),
        init: layout.init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    };
    Ok(vec![solve, ws, sub, o, decay, outer, add])
}

/// How many jobs a head's value columns are split over: the most, a power of
/// two dividing `vd`'s tiles, with `heads` heads' jobs within `units` units (at least one).
pub fn slices(heads: usize, [_, vd]: [usize; 2], units: usize) -> usize {
    let vt = vd / 32;
    let mut n = 1;
    while vt % (2 * n) == 0 && heads * 2 * n <= units {
        n *= 2;
    }
    n
}

/// `items` (each a head's `vd` columns) as `n` jobs a head, each `vd / n` columns: its state's,
/// `U`'s and its outputs' first column moved to its slice's. A block's other operands are the
/// head's.
pub fn sliced(items: &[Item], vd: usize, n: usize) -> Vec<Item> {
    assert!(
        n > 0 && vd % (32 * n) == 0,
        "{vd} columns in {n} slices of whole tiles"
    );
    let w = vd / n;
    items
        .iter()
        .flat_map(|it| {
            (0..n).map(move |j| Item {
                s: [it.s[0], it.s[1] + j * w],
                blocks: it
                    .blocks
                    .iter()
                    .map(|b| Block {
                        u: [b.u[0], b.u[1] + j * w],
                        o: [b.o[0], b.o[1] + j * w],
                        ..*b
                    })
                    .collect(),
            })
        })
        .collect()
}

/// A run of `count` whole tiles of `t`'s block at `at` (`extent` elements, `ct` tiles wide) into
/// the slots from `dst`.
fn read_run(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    ct: usize,
    dst: u64,
    what: &str,
) -> Result<[[u32; 8]; 3]> {
    let x = block_ref(t, at, extent, what)?;
    let count = extent[0].div_ceil(32) * extent[1].div_ceil(32);
    Ok([
        [
            record::READ_RUN,
            0,
            count as u32,
            dst as u32,
            0,
            ct as u32,
            0,
            0,
        ],
        x.encode()[0],
        x.encode()[1],
    ])
}

/// A run of `count` whole tiles from the slots at `src` to `t`'s block at `at` (`extent`
/// elements, one tile row or a run of whole tile rows as wide as `t`). A block of several tile
/// rows narrower than `t` is [`write_rows`].
fn write_run(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    src: u64,
    what: &str,
) -> Result<[[u32; 8]; 3]> {
    let x = block_ref(t, at, extent, what)?;
    let count = extent[0].div_ceil(32) * extent[1].div_ceil(32);
    Ok([
        [record::WRITE_RUN, 0, count as u32, src as u32, 0, 0, 0, 0],
        x.encode()[0],
        x.encode()[1],
    ])
}

/// [`write_run`] of a `[rows, cols]` block of whole tile rows, one run a tile row (`src`'s slots
/// row-major, `cols / 32` a row).
fn write_rows(
    t: &DramTensor,
    [r0, c0]: [usize; 2],
    [rows, cols]: [usize; 2],
    src: u64,
    what: &str,
) -> Result<Vec<[u32; 8]>> {
    let ct = cols / 32;
    let mut out = Vec::with_capacity(3 * rows / 32);
    for i in 0..rows / 32 {
        out.extend(write_run(
            t,
            [r0 + 32 * i, c0],
            [32, cols],
            slot(src, i * ct),
            what,
        )?);
    }
    Ok(out)
}

/// The in-order part of the chunkwise delta rule over the blocks and value heads of `items` (see
/// the module documentation), as one op: each head's state through L1 once for all its blocks, in
/// order; each block's outputs into whole tiles of a new `[out_rows, out_cols]` F32 tensor, each
/// head's state into `s_out` where given (`s` itself, in place), else into a new tensor of `s`'s
/// shape, returned beside the work. Every operand F32 (`[s, w, u, qg, p, kdt, gamma, a]`); `dims` is `[kd, vd]`, `vd` a
/// job's columns (the state's own width, or a slice of it), [`fits`]. Each item a job.
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks(
    alloc: &mut DramAlloc,
    [s, w, u, qg, p, kdt, gamma, a]: [&DramTensor; 8],
    s_out: Option<&DramTensor>,
    items: &[Item],
    [out_rows, out_cols]: [usize; 2],
    [kd, vd]: [usize; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<(Work, Option<DramTensor>)> {
    if let Some(t) = s_out {
        t.expect("the delta rule's state written", Elem::F32)?;
        if [t.rows, t.cols] != [s.rows, s.cols] {
            return Err(shape_error(format!(
                "a [{}, {}] state written to [{}, {}]",
                s.rows, s.cols, t.rows, t.cols
            )));
        }
    }
    for (t, what) in [
        (s, "state"),
        (w, "W"),
        (u, "U"),
        (qg, "Qg"),
        (p, "P"),
        (kdt, "Kd^T"),
        (gamma, "gamma"),
        (a, "A"),
    ] {
        t.expect(&format!("the delta rule's {what}"), Elem::F32)?;
    }
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    if !fits([kd, vd]) {
        return Err(shape_error(format!("a [{kd}, {vd}] state")));
    }
    let [kt, vt] = [kd / 32, vd / 32];
    // A job's state is whole tiles of a head's: the state's width is one head's, of which a job
    // takes all or a slice.
    if s.cols % vd != 0 {
        return Err(shape_error(format!(
            "a [{}, {}] state, for jobs {vd} wide",
            s.rows, s.cols
        )));
    }
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    if items.iter().any(|it| it.blocks.is_empty()) {
        return Err(shape_error("a head with no blocks"));
    }
    // A block's output tiles are written as one run: whole tiles of one tile row.
    let out_ok = |[r, c]: [usize; 2]| r % 32 == 0 && r + BLOCK <= out_rows && c + vd <= out_cols;
    if let Some((h, x)) = items
        .iter()
        .enumerate()
        .find_map(|(h, it)| it.blocks.iter().find(|x| !out_ok(x.o)).map(|x| (h, x)))
    {
        return Err(shape_error(format!("head {h}'s block {x:?}: its outputs")));
    }
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let out = DramTensor::alloc(alloc, out_rows, out_cols)?;
    let fresh = match s_out {
        Some(_) => None,
        None => match DramTensor::alloc(alloc, s.rows, s.cols) {
            Ok(t) => Some(t),
            Err(e) => {
                alloc.free(&out.placement);
                return Err(e);
            }
        },
    };
    let s_out = s_out.or(fresh.as_ref()).expect("a state to write");
    let result = (|| {
        let steps = kernels([kt, vt], route, fidelity)?;
        let mut jobs = Vec::with_capacity(items.len());
        for it in items {
            let blocks = it.blocks.len();
            let mut job = Vec::with_capacity(3 * steps.len() * blocks);
            for (i, x) in it.blocks.iter().enumerate() {
                let mut gather: Vec<[u32; 8]> = Vec::new();
                if i == 0 {
                    // The state, a run of whole tiles, once: it stays in L1 through the blocks.
                    gather.extend(read_run(s, it.s, [kd, vd], vt, at.s, "a head's state")?);
                }
                // `W`'s and `U`'s right-hand sides, one run, and `A`.
                gather.extend(read_run(w, x.w, [BLOCK, kd], kt, at.r, "a block's W")?);
                gather.extend(read_run(
                    u,
                    x.u,
                    [BLOCK, vd],
                    vt,
                    at.r + (kt as u64) * TILE_SLOT,
                    "a block's U",
                )?);
                gather.extend(read_run(a, x.a, [BLOCK, BLOCK], 1, at.a, "a block's A")?);
                gather.extend(read_run(qg, x.qg, [BLOCK, kd], kt, at.qg, "a block's Qg")?);
                gather.extend(read_run(
                    kdt,
                    x.kdt,
                    [kd, BLOCK],
                    1,
                    at.kdt,
                    "a block's Kd^T",
                )?);
                gather.extend(read_run(p, x.p, [BLOCK, BLOCK], 1, at.p, "a block's P")?);
                gather.extend(read_run(
                    gamma,
                    x.gamma,
                    [BLOCK, gamma.cols.min(BLOCK)],
                    1,
                    at.gamma,
                    "a block's gamma",
                )?);
                // The block's outputs; after the last, the state.
                let mut writes: Vec<[u32; 8]> = Vec::new();
                writes.extend(write_run(
                    &out,
                    x.o,
                    [BLOCK, vd],
                    at.o,
                    "a block's outputs",
                )?);
                if i + 1 == blocks {
                    writes.extend(write_rows(
                        s_out,
                        it.s,
                        [kd, vd],
                        at.s,
                        "a head's state written",
                    )?);
                }
                // A block's gather comes after the previous block's kernels (as `delta_rule`'s
                // tokens': `Session::execution_groups`, `op::RELEASED`), so it may refill the
                // block's slots.
                let last = steps.len() - 1;
                for (n, kernel) in steps.iter().enumerate() {
                    job.push(Step::List {
                        what: "delta rule blocks gather",
                        entries: if n == 0 {
                            std::mem::take(&mut gather)
                        } else {
                            Vec::new()
                        },
                    });
                    job.push(kernel.clone());
                    job.push(Step::List {
                        what: "delta rule blocks scatter",
                        entries: if n == last {
                            std::mem::take(&mut writes)
                        } else {
                            Vec::new()
                        },
                    });
                }
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        Ok(jobs)
    })();
    match result {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new(
                "delta_wy",
                [s, w, u, qg, p, kdt, gamma, a],
                [&out, s_out],
            );
            Ok((Work { desc, out, jobs }, fresh))
        }
        Err(e) => {
            alloc.free(&out.placement);
            if let Some(t) = &fresh {
                alloc.free(&t.placement);
            }
            Err(e)
        }
    }
}

// ============================================================================================
// Fused L1-resident raw WY block stage (`delta_blocks_raw`, Slice 3B)
//
// Starts directly from token-major `(s, q, k, v, g, beta)`, computes all per-block WY wide
// tensors wholly inside L1 (zero GDDR round-trips for `wy_wide` or `kdt`, zero `COPY_WORDS`,
// zero `tt-isa`/`tt-firmware` edits), runs the exact 7 recurrence kernels of `delta_blocks`,
// and writes `out` directly in token-major layout `[T, vh * vd_full]`.
// ============================================================================================

/// `Dst` row holding `g_scan` (`G[i]` broadcast across columns) in `prep_g_beta` while `OUT_ROW`
/// computes `exp(G[i])`. Disjoint from `A_ROW..SPILL_ROW` (0..320); well inside 32-bit `Dst` (512).
const G_SCAN_ROW: u32 = 320;

/// GPRs for multi-tile unpack/pack helpers in `delta_blocks_raw`.
const RAW_A_GPR: u32 = 32;
const RAW_B_GPR: u32 = 33;
const RAW_OUT_GPR: u32 = 34;

static RAW_PROBE_SKIP_DECAY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Gate-only negative control for [`delta_blocks_raw`]: skips multiplying `A`/`P` by their
/// decay masks (`strict`/`lower`) and leaves `grow`/`tail` as raw `exp` bypass.
#[doc(hidden)]
pub fn probe_delta_wy_raw(skip_decay: bool) {
    RAW_PROBE_SKIP_DECAY.store(skip_decay, std::sync::atomic::Ordering::Relaxed);
}

#[doc(hidden)]
pub fn probing_raw() -> bool {
    RAW_PROBE_SKIP_DECAY.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Copy, Clone, Debug)]
struct RawSlots {
    inner: Slots,
    q_raw: u64,
    k_raw: u64,
    v_raw: u64,
    g_tile: u64,
    beta_tile: u64,
    beta_col: u64,
    g_scan: u64,
    grow: u64,
    tail: u64,
    strict: u64,
    lower: u64,
    kbeta: u64,
    kd_tmp: u64,
    a_raw: u64,
    p_raw: u64,
}

fn raw_tiles_needed([kt, vt]: [usize; 2]) -> usize {
    tiles_needed([kt, vt]) + 4 * kt + vt + 10
}

fn plan_raw_slots([kt, vt]: [usize; 2]) -> Option<RawSlots> {
    let arena = crate::l1::arena();
    if kt == 0 || vt == 0 || raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT > arena.len() {
        return None;
    }
    let inner = plan_slots([kt, vt])?;
    let mut at = arena.base + tiles_needed([kt, vt]) as u64 * TILE_SLOT;
    let mut take = |n: usize| {
        let here = at;
        at += n as u64 * TILE_SLOT;
        here
    };
    Some(RawSlots {
        inner,
        q_raw: take(kt),
        k_raw: take(kt),
        v_raw: take(vt),
        g_tile: take(1),
        beta_tile: take(1),
        beta_col: take(1),
        g_scan: take(1),
        grow: take(1),
        tail: take(1),
        strict: take(1),
        lower: take(1),
        kbeta: take(kt),
        kd_tmp: take(kt),
        a_raw: take(1),
        p_raw: take(1),
    })
}

/// Whether [`delta_blocks_raw`] fits a `[kd, vd]`-tile job in L1 and program cache.
pub fn fits_raw([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    fits([kd, vd])
        && plan_raw_slots([kt, vt]).is_some()
        && matmul::plan_layout_in([2, kt, 1], L1Format::Fp32, Staging::Slots).is_ok()
}

/// Pack one `Dst` tile base (`row`) to L1 slot `dst` using `RAW_OUT_GPR`.
fn pack_one_tile(pack: &mut Vec<tt_isa::isa::Instruction>, dst: u64, row: u32) {
    use tt_isa::backend::set_gpr;
    pack.extend(
        set_gpr(
            RAW_OUT_GPR,
            crate::datapath::pack_dest_units(dst + TILE_DATA),
        )
        .unwrap(),
    );
    pack.extend(crate::datapath::pack_tile_from_dst_gpr_as(
        RAW_OUT_GPR,
        None,
        row,
        L1Format::Fp32,
    ));
}

/// Unpack one L1 tile at `src` into `Dst` at `dst_row` using `gpr`.
fn unpack_one_tile(unpack: &mut Vec<tt_isa::isa::Instruction>, src: u64, dst_row: u32, gpr: u32) {
    use tt_isa::backend::set_gpr;
    unpack.extend(set_gpr(gpr, crate::datapath::tile_base_units(src)).unwrap());
    unpack.extend(crate::datapath::unpack_datums_to_dst_gpr(
        gpr,
        None,
        crate::datapath::TILE_DATUMS,
        dst_row,
    ));
}

/// SFPU math body for K0a (`prep_g_beta`):
/// - Inputs: `A_ROW` (`g_tile`), `B_ROW` (`beta_tile`).
/// - Outputs:
///   - `B_ROW`: `beta_col` (`beta[i]` broadcast across all 32 cols)
///   - `G_SCAN_ROW`: `g_scan` (`G[i] = cumsum(g)[i]` broadcast across all 32 cols)
///   - `OUT_ROW`: `grow` (`exp(G[i])`)
///   - `C_ROW`: `gamma` (`exp(G[31])`)
///   - `SPILL_ROW`: `tail` (`exp(G[31] - G[i])`)
pub(crate) fn prep_g_beta_code(col: u32, skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);
    // 1. Broadcast `beta[:, col]` in `B_ROW` and `g[:, col]` in `A_ROW`.
    p.broadcast_col(B_ROW, col);
    p.broadcast_col(A_ROW, col);

    // 2. Inclusive sum scan along rows `0..32` on col-half 0 (identical across all cols).
    //    Matches `sfpu::scan::ScanOp::Sum`'s exact `transpose4` + `add` order.
    p.loadi_bits(LReg::L4, 0);
    for g in 0..8u32 {
        let row = if g < 4 { 4 * g } else { 32 + 4 * (g - 4) };
        p.load(LReg::L0, Format::Fp32, A_ROW + row);
        p.transpose4();
        for reg in [LReg::L0, LReg::L1, LReg::L2, LReg::L3] {
            p.add(LReg::L4, reg, LReg::L4);
            p.mov(LReg::L4, reg);
        }
        p.transpose4();
        for d in [0u32, 2, 16, 18] {
            p.store(LReg::L0, Format::Int32, G_SCAN_ROW + row + d);
            p.store(LReg::L0, Format::Int32, OUT_ROW + row + d);
        }
    }

    // 3. Broadcast `G[31]` (lane row 3 of `G_SCAN_ROW + 44`) into every row & col of `C_ROW`.
    p.load(LReg::L0, Format::Int32, G_SCAN_ROW + 44);
    p.transpose4();
    p.mov(LReg::L3, LReg::L0);
    p.mov(LReg::L3, LReg::L1);
    p.mov(LReg::L3, LReg::L2);
    p.transpose4();
    p.for_each_row_group(64, |p, o| {
        p.store(LReg::L0, Format::Int32, C_ROW + o);
    });

    // 4. `SPILL_ROW = C_ROW - G_SCAN_ROW` (`G[31] - G[i]`), or zeroed under `skip_decay`.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, C_ROW + o);
            p.load(LReg::L1, Format::Fp32, G_SCAN_ROW + o);
            p.sub(LReg::L0, LReg::L1, LReg::L0);
            p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        }
    });

    // 5. `exp` on `OUT_ROW` (`grow`), `C_ROW` (`gamma`), `SPILL_ROW` (`tail`).
    for dst in [OUT_ROW, C_ROW, SPILL_ROW] {
        p.for_each_row_group(64, |p, o| {
            if skip_decay {
                p.store(LReg::ONE, Format::Fp32, dst + o);
            } else {
                p.load(LReg::L0, Format::Fp32, dst + o);
                crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
                p.store(LReg::L7, Format::Fp32, dst + o);
            }
        });
    }
    p.finish_code()
}

/// SFPU math body for K0b (`decay_masks`):
/// - Input: `A_ROW` (`g_scan`, where every column of row `i` holds `G[i]`).
/// - Outputs:
///   - `OUT_ROW`: `strict` (`i > j ? exp(G[i] - G[j]) : 0.0`)
///   - `C_ROW`: `lower` (`i >= j ? exp(G[i] - G[j]) : 0.0`)
pub(crate) fn decay_masks_code(skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Cond, Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);

    // 1. Construct `G_col[i, j] = G[j]` in `B_ROW` across the 4 8-column blocks.
    //    `SFPTRANSP` transposes both `L0..L3` and `L4..L7`, so keep the running `G_col`
    //    row in `SPILL_ROW` across each `transpose4()` and match `2 * col_lane = LANE_X2 & 14`.
    for face_col in 0..2u32 {
        for parity in 0..2u32 {
            let block_off = 16 * face_col + 2 * parity;
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW);
            for k in 0..4u32 {
                let g_src = 4 * face_col + k;
                let row_src = if g_src < 4 {
                    4 * g_src
                } else {
                    32 + 4 * (g_src - 4)
                };
                p.load(LReg::L0, Format::Int32, A_ROW + row_src);
                p.mov(LReg::L0, LReg::L1);
                p.mov(LReg::L0, LReg::L2);
                p.mov(LReg::L0, LReg::L3);
                p.transpose4();
                let (even_r, odd_r) = if parity == 0 {
                    (LReg::L0, LReg::L2)
                } else {
                    (LReg::L1, LReg::L3)
                };
                p.load(LReg::L4, Format::Int32, SPILL_ROW);
                p.loadi_bits(LReg::L6, 14);
                p.and(LReg::LANE_X2, LReg::L6, LReg::L5);
                p.iadd_imm(LReg::L5, -(4 * k as i32), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(even_r, LReg::L4));
                p.iadd_imm(LReg::L5, -(4 * k as i32 + 2), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(odd_r, LReg::L4));
                p.store(LReg::L4, Format::Int32, SPILL_ROW);
            }
            p.load(LReg::L4, Format::Int32, SPILL_ROW);
            for row_base in [0u32, 32] {
                for r in 0..4u32 {
                    p.store(
                        LReg::L4,
                        Format::Int32,
                        B_ROW + row_base + block_off + 4 * r,
                    );
                }
            }
        }
    }

    // 2. Compute `diff = A_ROW - B_ROW` into `SPILL_ROW`, zero `OUT_ROW` and `C_ROW`.
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.sub(LReg::L0, LReg::L1, LReg::L0);
        p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
        p.store(LReg::ZERO, Format::Int32, C_ROW + o);
    });

    // 3. `exp(diff)` via ONE `REPLAY`-looped row group over all 64 rows, then zero F1 (16..32).
    //    `F2` (32..48) has all `i > j`; `F0`/`F3` get masked in step 4.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ONE, Format::Fp32, OUT_ROW + o);
            p.store(LReg::ONE, Format::Fp32, C_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, SPILL_ROW + o);
            crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
            p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            p.store(LReg::L7, Format::Fp32, C_ROW + o);
        }
    });
    for r in 0..4u32 {
        for half in [0u32, 2] {
            let o = 16 + 4 * r + half;
            p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
            p.store(LReg::ZERO, Format::Int32, C_ROW + o);
        }
    }

    // 4. Mask upper triangle of F0 (0..16) and F3 (48..64): `strict` zeros `i <= j`, `lower` zeros `i < j`.
    //    Inside a 16x16 face: `row = 4 * r + lane_row`, `col = 2 * col_lane + parity`.
    p.loadi_bits(LReg::L4, (-4i32) as u32);
    p.mov(LReg::LANE_X2, LReg::L5);
    p.shr_by(LReg::L4, LReg::L5); // L5 = lane_row (0..3)
    p.loadi_bits(LReg::L6, 14);
    p.and(LReg::LANE_X2, LReg::L6, LReg::L6); // L6 = 2 * col_lane (0,2,..,14)
    for r in 0..4u32 {
        p.iadd_imm(LReg::L5, 4 * r as i32, LReg::L1); // L1 = row (0..15)
        for parity in 0..2u32 {
            let half = 2 * parity;
            if parity == 0 {
                p.mov(LReg::L6, LReg::L2);
            } else {
                p.iadd_imm(LReg::L6, 1, LReg::L2);
            }
            p.isub_from(LReg::L1, LReg::L2); // L2 = row - col
                                             // lower (`C_ROW`): zero where `row - col < 0`.
            p.if_(Cond::Lt0(LReg::L2), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, C_ROW + face + 4 * r + half);
                }
            });
            // strict (`OUT_ROW`): zero where `row - col - 1 < 0` (i.e., `row <= col`).
            p.iadd_imm(LReg::L2, -1, LReg::L3);
            p.if_(Cond::Lt0(LReg::L3), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, OUT_ROW + face + 4 * r + half);
                }
            });
        }
    }
    p.finish_code()
}

/// Build the 3-role program for K0a (`prep_g_beta`).
#[allow(clippy::too_many_arguments)]
fn prep_g_beta_step(
    g_at: u64,
    beta_at: u64,
    beta_col_at: u64,
    g_scan_at: u64,
    grow_at: u64,
    gamma_at: u64,
    tail_at: u64,
    col: u32,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
    skip_decay: bool,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, g_at);
    unpack.extend(crate::datapath::config_program(&words));
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, g_at, sk::A_ROW, RAW_A_GPR);
    unpack_one_tile(&mut unpack, beta_at, sk::B_ROW, RAW_B_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = prep_g_beta_code(col, skip_decay);
    let mut math = vec![crate::datapath::state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    let math_loops: Vec<crate::code::Loop> = body
        .loops
        .iter()
        .map(|l| crate::code::Loop {
            start: l.start + at,
            ..*l
        })
        .collect();
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));

    let mut pack = vec![crate::datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack_one_tile(&mut pack, beta_col_at, sk::B_ROW);
    pack_one_tile(&mut pack, g_scan_at, G_SCAN_ROW);
    pack_one_tile(&mut pack, grow_at, sk::OUT_ROW);
    pack_one_tile(&mut pack, gamma_at, sk::C_ROW);
    pack_one_tile(&mut pack, tail_at, sk::SPILL_ROW);
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let loops = [Vec::new(), math_loops, Vec::new()];
    let roles = [unpack, math, pack];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("prep_g_beta role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Build the 3-role program for K0b (`decay_masks`).
fn decay_masks_step(
    g_scan_at: u64,
    strict_at: u64,
    lower_at: u64,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
    skip_decay: bool,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, g_scan_at);
    unpack.extend(crate::datapath::config_program(&words));
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, g_scan_at, sk::A_ROW, RAW_A_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = decay_masks_code(skip_decay);
    let mut math = vec![crate::datapath::state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    let math_loops: Vec<crate::code::Loop> = body
        .loops
        .iter()
        .map(|l| crate::code::Loop {
            start: l.start + at,
            ..*l
        })
        .collect();
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));

    let mut pack = vec![crate::datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack_one_tile(&mut pack, strict_at, sk::OUT_ROW);
    pack_one_tile(&mut pack, lower_at, sk::C_ROW);
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let loops = [Vec::new(), math_loops, Vec::new()];
    let roles = [unpack, math, pack];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("decay_masks role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Hardware L1 tile transpose (`kt` tiles from `src` to `dst`) via `unpack_src_transposed_config`
/// (`Haloize_mode = 1`, TF32 matching `outer`'s `SrcRoute::Tf32FromFp32`) + `MOVA2D(move8_rows=1)`.
fn transpose_kdt_step(
    src_base: u64,
    dst_base: u64,
    kt: usize,
    route: SrcRoute,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::cfg::generated::alu;
    use tt_isa::isa::generated::encode;
    use tt_isa::matrix::Banks;
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::src_thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut math = matmul::math_prelude();
    let mut pack = vec![crate::datapath::state_id()];

    let mut banks = Banks::after_reset();
    for t in 0..kt {
        let src = src_base + t as u64 * TILE_SLOT;
        let dst = dst_base + t as u64 * TILE_SLOT;
        for (out_f, src_f) in [0u32, 2, 1, 3].into_iter().enumerate() {
            let last_face = out_f == 3;
            unpack.extend(sync::take(sems.free, Before::UNPACKER));
            let mut words = backend::ConfigWords::new();
            crate::datapath::unpack_src_transposed_config(
                &mut words,
                crate::datapath::flat_descriptor(256),
                src + src_f as u64 * 1024,
                route.formats().1,
            )
            .map_err(|e| shape_error(format!("transpose_kdt config: {e:?}")))?;
            words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
            words
                .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1)
                .unwrap();
            unpack.extend(crate::datapath::config_program(&words));
            unpack.push(crate::datapath::set_adc_x(
                crate::datapath::Unpacker::SrcA,
                0,
                255,
            ));
            let (u, next) = banks
                .unpack_a(encode::UnpacrRegular::ZERO.multi_context_mode(1))
                .unwrap();
            unpack.push(u);
            unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

            math.extend(sync::take(sems.unpacked, Before::MATRIX));
            let (m0, next) = next
                .mova2d(
                    encode::Mova2D::ZERO
                        .move8_rows(1)
                        .src_row(0)
                        .dst_row(out_f as u32 * 16),
                )
                .unwrap();
            math.push(m0);
            let (m1, next) = next
                .mova2d(
                    encode::Mova2D::ZERO
                        .move8_rows(1)
                        .src_row(8)
                        .dst_row(out_f as u32 * 16 + 8),
                )
                .unwrap();
            math.push(m1);
            math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
            let (rel, next) = next.release_a().unwrap();
            math.push(rel);
            banks = next;
            math.extend(sync::post_after(
                Unit::Matrix,
                if last_face { sems.computed } else { sems.free },
            ));
        }
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack_one_tile(&mut pack, dst, 0);
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let roles = [unpack, math, pack];
    let loops = [Vec::new(), Vec::new(), Vec::new()];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("transpose_kdt role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Build the 17 `col`-independent kernels for [`delta_blocks_raw`] (memoized once per
/// `(tiles, route, fidelity, arena.end, probing_solve, probing_raw)`).
fn raw_shared_kernels(
    [kt, vt]: [usize; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], SrcRoute, Fidelity, u64, bool, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        [kt, vt],
        route,
        fidelity,
        crate::l1::arena().end,
        crate::sfpu::solve::probing(),
        probing_raw(),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = (|| -> Result<Vec<Step>> {
        let at =
            plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
        crate::l1::note_planned_top(
            crate::l1::arena().base + raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT,
        );
        let skip_decay = probing_raw();
        let planned_1 = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
        let masks = decay_masks_step(
            at.g_scan,
            at.strict,
            at.lower,
            planned_1.sems,
            planned_1.init.clone(),
            skip_decay,
        )?;

        let sfpu_on = |kind: u32, bcast: Broadcast, tiles: usize, a: u64, b: u64, out: u64| {
            let (operands, code) = crate::sfpu::ops::code_for_rows(kind, [0.0, 0.0], bcast, 32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
            let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
            let layout = sk::Layout {
                tiles,
                a_at: a,
                b_at: Some(b),
                b_once: bcast == Broadcast::Col,
                b_per: None,
                c_at: None,
                out_at: out,
                sems: planned.sems,
                init: planned.init,
            };
            let (roles, loops) = sk::roles_code(&layout, operands, &code);
            Ok::<_, TensorError>(Step::Kernel {
                roles: Arc::new(roles),
                init: layout.init,
                mop: Box::new([None; 3]),
                loops: Arc::new(loops),
                half: None,
            })
        };

        let kbeta = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.beta_col,
            at.kbeta,
        )?;
        let rw = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.kbeta,
            at.grow,
            at.inner.r,
        )?;
        let ru = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            vt,
            at.v_raw,
            at.beta_col,
            at.inner.r + kt as u64 * TILE_SLOT,
        )?;
        let qg = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.q_raw,
            at.grow,
            at.inner.qg,
        )?;
        let kd_tmp = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.tail,
            at.kd_tmp,
        )?;

        // `A_raw = kbeta @ k_raw^T`, `P_raw = q_raw @ k_raw^T` (1 matmul kernel, `b_transposed = true`).
        let ap_layout = matmul::plan_layout_in([2, kt, 1], L1Format::Fp32, Staging::Slots)
            .map_err(shape_error)?;
        let ap_outs = vec![
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.kbeta, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.a_raw + TILE_DATA,
            },
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.q_raw, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.p_raw + TILE_DATA,
            },
        ];
        let (ap_roles, ap_mop) = matmul::matmul_kernel_with(
            &ap_outs,
            ap_layout.sems,
            route.src_formats(),
            fidelity,
            false,
            true,
            LiveRows::All,
        );
        let ap_mm = Step::Kernel {
            roles: Arc::new(ap_roles),
            init: ap_layout.init,
            mop: Box::new(ap_mop),
            loops: Default::default(),
            half: None,
        };

        let mask_a = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.a_raw,
            at.strict,
            at.inner.a,
        )?;
        let mask_p = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.p_raw,
            at.lower,
            at.inner.p,
        )?;
        let kdt = transpose_kdt_step(
            at.kd_tmp,
            at.inner.kdt,
            kt,
            route,
            planned_1.sems,
            planned_1.init.clone(),
        )?;

        let inner = build_kernels([kt, vt], route, fidelity)?;
        let mut all = vec![masks, kbeta, rw, ru, qg, kd_tmp, ap_mm, mask_a, mask_p, kdt];
        all.extend(inner);
        Ok(all)
    })();
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

/// Build the full per-block kernel sequence for [`delta_blocks_raw`], sharing the 17
/// `col`-independent kernels by `Arc` across all `col` values.
fn build_raw_kernels(
    [kt, vt]: [usize; 2],
    col: u32,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Vec<Step>> {
    let at = plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
    let skip_decay = probing_raw();
    let planned_1 = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let prep_g = prep_g_beta_step(
        at.g_tile,
        at.beta_tile,
        at.beta_col,
        at.g_scan,
        at.grow,
        at.inner.gamma,
        at.tail,
        col,
        planned_1.sems,
        planned_1.init,
        skip_decay,
    )?;
    let shared = raw_shared_kernels([kt, vt], route, fidelity)?;
    let mut all = Vec::with_capacity(1 + shared.len());
    all.push(prep_g);
    all.extend(shared.iter().cloned());
    Ok(all)
}

fn raw_kernels(
    tiles: [usize; 2],
    col: u32,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], u32, SrcRoute, Fidelity, u64, bool, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        tiles,
        col,
        route,
        fidelity,
        crate::l1::arena().end,
        crate::sfpu::solve::probing(),
        probing_raw(),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_raw_kernels(tiles, col, route, fidelity);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

/// What [`delta_blocks_raw`] refuses of its operands.
fn check_raw(
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
) -> Result<()> {
    for (t, what) in [
        (s, "state"),
        (q, "Q"),
        (k, "K"),
        (v, "V"),
        (g, "g"),
        (beta, "beta"),
    ] {
        t.expect(&format!("the raw delta rule's {what}"), Elem::F32)?;
    }
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let t_rows = q.rows;
    if t_rows == 0
        || t_rows % BLOCK != 0
        || kh == 0
        || vh == 0
        || vh % kh != 0
        || kd == 0
        || vd_full == 0
        || kd % 32 != 0
        || vd_full % 32 != 0
        || q.cols != kh * kd
        || k.rows != t_rows
        || k.cols != kh * kd
        || v.rows != t_rows
        || v.cols != vh * vd_full
        || g.rows != t_rows
        || g.cols != vh
        || beta.rows != t_rows
        || beta.cols != vh
        || s.rows != vh * kd
        || s.cols != vd_full
    {
        return Err(shape_error(format!(
            "raw shape mismatch: T={t_rows} kh={kh} vh={vh} kd={kd} vd={vd_full} q=[{},{}] k=[{},{}] v=[{},{}] g=[{},{}] beta=[{},{}] s=[{},{}]",
            q.rows, q.cols, k.rows, k.cols, v.rows, v.cols, g.rows, g.cols, beta.rows, beta.cols, s.rows, s.cols
        )));
    }
    if let Some(t) = s_out {
        t.expect("the raw delta rule's state written", Elem::F32)?;
        if [t.rows, t.cols] != [s.rows, s.cols] {
            return Err(shape_error(format!(
                "a [{}, {}] state written to [{}, {}]",
                s.rows, s.cols, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// Fused L1-resident chunkwise delta rule starting directly from token-major
/// `[s, q, k, v, g, beta]` and writing token-major `out` `[T, vh * vd_full]` (`T = nb * 32`).
///
/// - `s`: `[vh * kd, vd_full]`
/// - `q`, `k`: `[T, kh * kd]` (`vh % kh == 0`)
/// - `v`: `[T, vh * vd_full]`
/// - `g`, `beta`: `[T, vh]` (padding rows already masked to `0.0`)
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks_raw(
    alloc: &mut DramAlloc,
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<(Work, Option<DramTensor>)> {
    check_raw([s, q, k, v, g, beta], s_out, [kh, vh, kd, vd_full], route)?;
    let t_rows = q.rows;
    let split = slices(vh, [kd, vd_full], units.max(1));
    let vd = vd_full / split;
    if !fits_raw([kd, vd]) {
        return Err(shape_error(format!("raw [{kd}, {vd}] does not fit L1")));
    }
    let [kt, vt] = [kd / 32, vd / 32];
    let at = plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
    let nb = t_rows / BLOCK;
    let groups = vh / kh;

    let out = DramTensor::alloc(alloc, t_rows, vh * vd_full)?;
    let fresh = match s_out {
        Some(_) => None,
        None => match DramTensor::alloc(alloc, s.rows, s.cols) {
            Ok(t) => Some(t),
            Err(e) => {
                alloc.free(&out.placement);
                return Err(e);
            }
        },
    };
    let s_out = s_out.or(fresh.as_ref()).expect("a state to write");

    let result = (|| {
        let mut jobs = Vec::with_capacity(vh * split);
        for h in 0..vh {
            let k_head = h / groups;
            let col = (h % 32) as u32;
            let g_col0 = (h / 32) * 32;
            let steps = raw_kernels([kt, vt], col, route, fidelity)?;
            let last_step = steps.len() - 1;
            for sj in 0..split {
                let c_off = sj * vd;
                let mut job = Vec::with_capacity(3 * steps.len() * nb);
                for b in 0..nb {
                    let r0 = b * BLOCK;
                    let mut gather: Vec<[u32; 8]> = Vec::new();
                    if b == 0 {
                        gather.extend(read_run(
                            s,
                            [h * kd, c_off],
                            [kd, vd],
                            vt,
                            at.inner.s,
                            "a head's state",
                        )?);
                    }
                    gather.extend(read_run(
                        q,
                        [r0, k_head * kd],
                        [BLOCK, kd],
                        kt,
                        at.q_raw,
                        "a block's Q",
                    )?);
                    gather.extend(read_run(
                        k,
                        [r0, k_head * kd],
                        [BLOCK, kd],
                        kt,
                        at.k_raw,
                        "a block's K",
                    )?);
                    gather.extend(read_run(
                        v,
                        [r0, h * vd_full + c_off],
                        [BLOCK, vd],
                        vt,
                        at.v_raw,
                        "a block's V",
                    )?);
                    let g_w = (g.cols - g_col0).min(BLOCK);
                    gather.extend(read_run(
                        g,
                        [r0, g_col0],
                        [BLOCK, g_w],
                        1,
                        at.g_tile,
                        "a block's g",
                    )?);
                    gather.extend(read_run(
                        beta,
                        [r0, g_col0],
                        [BLOCK, g_w],
                        1,
                        at.beta_tile,
                        "a block's beta",
                    )?);

                    let mut writes: Vec<[u32; 8]> = Vec::new();
                    writes.extend(write_run(
                        &out,
                        [r0, h * vd_full + c_off],
                        [BLOCK, vd],
                        at.inner.o,
                        "a block's token-major output",
                    )?);
                    if b + 1 == nb {
                        writes.extend(write_rows(
                            s_out,
                            [h * kd, c_off],
                            [kd, vd],
                            at.inner.s,
                            "a head's state written",
                        )?);
                    }
                    for (n, kernel) in steps.iter().enumerate() {
                        job.push(Step::List {
                            what: "delta rule raw gather",
                            entries: if n == 0 {
                                std::mem::take(&mut gather)
                            } else {
                                Vec::new()
                            },
                        });
                        job.push(kernel.clone());
                        job.push(Step::List {
                            what: "delta rule raw scatter",
                            entries: if n == last_step {
                                std::mem::take(&mut writes)
                            } else {
                                Vec::new()
                            },
                        });
                    }
                }
                crate::tensor::share_semaphore_init(&mut job);
                jobs.push(job);
            }
        }
        Ok(jobs)
    })();
    match result {
        Ok(jobs) => {
            let desc =
                crate::graph::OpDesc::new("delta_wy_raw", [s, q, k, v, g, beta], [&out, s_out]);
            Ok((Work { desc, out, jobs }, fresh))
        }
        Err(e) => {
            alloc.free(&out.placement);
            if let Some(t) = &fresh {
                alloc.free(&t.placement);
            }
            Err(e)
        }
    }
}

// ============================================================================================
// The raw rule in two stages (`delta_blocks_split`)
//
// `delta_blocks_raw` is one job a (value head, slice of its columns), so a chunk's blocks run one
// after another on at most `vh * vd / 32` units. Of a block's kernels only the recurrence reads the
// state: the rest is one item a (value head, block), dealt over every unit in a first op, and the
// recurrence alone is the second. The kernels, their order within a block and so every bit are
// `delta_blocks_raw`'s.
// ============================================================================================

/// `prep_g`, `masks`, `kbeta`, `rw`, `ru`, `qg`, `kd_tmp`, `ap`, `mask_a`, `mask_p`, `kdt` and the
/// solve: what [`raw_kernels`] runs before a block's recurrence.
const WIDE_KERNELS: usize = 12;

/// Gate-only: whether [`delta_blocks_split`] runs (1), never (2), or where it pays (0).
static SPLIT_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the raw rule's two stages on or off, or `None` for the choice. The same bits either way:
/// for gates and timing.
#[doc(hidden)]
pub fn probe_delta_split(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    SPLIT_PROBE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The wide stage's tiles of a (value head, block), in one tile row of the tensor between the
/// stages: `W | U` (`kt + vt`), `Qg` (`kt`), `P`, `Kd^T` (`kt`), `gamma`.
#[derive(Copy, Clone, Debug)]
struct Wide {
    kt: usize,
    vt: usize,
}

impl Wide {
    fn u(self) -> usize {
        self.kt
    }
    fn qg(self) -> usize {
        self.kt + self.vt
    }
    fn p(self) -> usize {
        self.qg() + self.kt
    }
    fn kdt(self) -> usize {
        self.p() + 1
    }
    fn gamma(self) -> usize {
        self.kdt() + self.kt
    }
    fn tiles(self) -> usize {
        self.gamma() + 1
    }
}

/// `S = gamma S + D` over `tiles` tiles in place (`gamma`'s column broadcast): `MUL` then `ADD` of
/// [`build_kernels`]' decay and add, the product kept in a register between them.
fn decay_add_math() -> crate::code::Code {
    use crate::sfpu::{Format, LReg, Program};
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, sk::A_ROW + o);
        p.load(LReg::L1, Format::Fp32, sk::C_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L0);
        p.load(LReg::L1, Format::Fp32, sk::B_ROW + o);
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, sk::OUT_ROW + o);
    });
    p.finish_code()
}

/// The three roles of [`decay_add_math`] over `tiles` tiles at `s_at` (read and written) and `d_at`.
fn decay_add_step(
    s_at: u64,
    d_at: u64,
    gamma_at: u64,
    tiles: usize,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
) -> Result<Step> {
    use crate::code::Loop;
    use crate::datapath::{
        pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units,
        unpack_datums_to_dst_gpr, TILE_DATUMS,
    };
    use tt_isa::backend::{self, set_gpr, Before};
    use tt_isa::sync::{self, Unit};
    const STRIDE_GPR: u32 = 36;
    const PACK_STRIDE_GPR: u32 = 38;
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("a slot below the arena");
    let block = |at: usize, len: usize, count: usize| Loop {
        start: at as u32,
        len: (len - at) as u32,
        count: count as u32,
    };

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, s_at);
    unpack.extend(crate::datapath::config_program(&words));
    for (gpr, v) in [
        (STRIDE_GPR, stride),
        (RAW_A_GPR, back(tile_base_units(s_at))),
        (RAW_B_GPR, back(tile_base_units(d_at))),
    ] {
        unpack.extend(set_gpr(gpr, v).unwrap());
    }
    // `gamma`'s tile once, with `Dst` free, then the tiles.
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, gamma_at, sk::C_ROW, RAW_OUT_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let at = unpack.len();
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    for (gpr, row) in [(RAW_A_GPR, sk::A_ROW), (RAW_B_GPR, sk::B_ROW)] {
        unpack.extend(unpack_datums_to_dst_gpr(
            gpr,
            Some(STRIDE_GPR),
            TILE_DATUMS,
            row,
        ));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let unpack_loops = vec![block(at, unpack.len(), tiles)];
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let mut spread = crate::sfpu::Program::with_policy(crate::sfpu::LoopPolicy::Unrolled);
    spread.broadcast_col0(sk::C_ROW);
    math.extend(spread.finish());
    math.extend(sync::post_after(Unit::Sfpu, sems.free));
    let body = decay_add_math();
    let at = math.len();
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let inner = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    let mut math_loops = vec![block(at, math.len(), tiles)];
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + inner,
        ..*l
    }));

    let mut pack = vec![state_id()];
    pack.extend(set_gpr(PACK_STRIDE_GPR, stride).unwrap());
    pack.extend(set_gpr(RAW_OUT_GPR, back(pack_dest_units(s_at + TILE_DATA))).unwrap());
    let at = pack.len();
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        RAW_OUT_GPR,
        Some(PACK_STRIDE_GPR),
        sk::OUT_ROW,
        L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![block(at, pack.len(), tiles)];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let roles = [unpack, math, pack];
    let mut loops = [unpack_loops, math_loops, pack_loops];
    if tiles == 1 {
        // One pass needs no loop.
        for l in &mut loops {
            l.retain(|l| l.count > 1);
        }
    }
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("decay_add role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// The recurrence's kernels for `[kt, vt]`: `W S`, `V'`, the outputs, `Kd^T V'` and
/// [`decay_add_step`], over [`plan_slots`]' slots.
fn recurrence_kernels(tiles: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Vec<Step>> {
    let [kt, vt] = tiles;
    let at = plan_slots(tiles).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let all = kernels(tiles, route, fidelity)?;
    let [_solve, ws, sub, o, _decay, outer, _add] = &all[..] else {
        return Err(shape_error("not seven kernels a block"));
    };
    let planned = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let decay_add = decay_add_step(
        at.s,
        at.outer,
        at.gamma,
        kt * vt,
        planned.sems,
        planned.init,
    )?;
    Ok(vec![
        ws.clone(),
        sub.clone(),
        o.clone(),
        outer.clone(),
        decay_add,
    ])
}

/// Whether [`delta_blocks_split`] beats [`delta_blocks_raw`] for `nb` blocks of `vh` heads in
/// `jobs` recurrence jobs on `units` units: from two blocks, where units would stand idle. At
/// Qwen4's shape on card 0 (performance contract, `step428_delta_wy_raw::probe_delta_split_times`,
/// 1798053482), one stage against two, us: one block 134.4 / 138.8, two 208.3 / 159.9, eight
/// 699.9 / 434.5, 32 2,674.0 / 1,242.8, 64 5,291.0 / 2,375.8.
pub(crate) fn split_pays(nb: usize, jobs: usize, units: usize) -> bool {
    match SPLIT_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => nb >= 2 && jobs < units,
    }
}

/// Whether both of [`delta_blocks_split`]'s stages fit L1 for heads of `[kd, vd]` whose recurrence
/// takes `job_vd` columns a job.
pub(crate) fn fits_split([kd, vd]: [usize; 2], job_vd: usize) -> bool {
    fits_raw([kd, vd]) && fits([kd, job_vd])
}

/// What [`delta_blocks_split`] returns: the wide stage, the recurrence (whose `Work::out` is the
/// rule's output), the state where the caller gave none to write, and the tensor between the
/// stages, the caller's to free once both are queued.
pub struct SplitWork {
    pub wide: Vec<crate::tensor::Job>,
    pub wide_desc: crate::graph::OpDesc,
    pub recurrence: Work,
    /// What the recurrence plans of L1, to note once the wide stage is submitted
    /// (`crate::l1::note_planned`): a capture keeps it an op.
    pub(crate) recurrence_planned: crate::l1::Planned,
    pub fresh: Option<DramTensor>,
    pub between: DramTensor,
}

/// [`delta_blocks_raw`], bit for bit, as two ops: its wide part, an item a (value head, block), over
/// `units` units; then the recurrence, a job a (value head, slice of its columns).
///
/// Both stages keep two batches in flight. The wide stage reads an item's rows while the item
/// before is in its solve, which reads none of their slots. The recurrence reads each operand of
/// the next block once this block's last kernel on its slot is done.
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks_split(
    alloc: &mut DramAlloc,
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<SplitWork> {
    check_raw([s, q, k, v, g, beta], s_out, [kh, vh, kd, vd_full], route)?;
    let split = slices(vh, [kd, vd_full], units.max(1));
    let vd = vd_full / split;
    if !fits_split([kd, vd_full], vd) {
        return Err(shape_error(format!(
            "raw [{kd}, {vd_full}] in two stages does not fit L1"
        )));
    }
    let [kt, vt, vt_full] = [kd / 32, vd / 32, vd_full / 32];
    let raw = plan_raw_slots([kt, vt_full]).ok_or_else(|| shape_error("a wide item's slots"))?;
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let nb = q.rows / BLOCK;
    let groups = vh / kh;
    let z = Wide { kt, vt: vt_full };

    let mut made: Vec<DramTensor> = Vec::new();
    let mut make = |rows: usize, cols: usize| -> Result<DramTensor> {
        match DramTensor::alloc(alloc, rows, cols) {
            Ok(t) => {
                made.push(t.clone());
                Ok(t)
            }
            Err(e) => {
                for t in &made {
                    alloc.free(&t.placement);
                }
                Err(e)
            }
        }
    };
    let out = make(q.rows, vh * vd_full)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(make(s.rows, s.cols)?),
    };
    let between = make(vh * nb * BLOCK, z.tiles() * 32)?;
    let s_to = s_out.or(fresh.as_ref()).expect("a state to write");

    type Jobs = Vec<crate::tensor::Job>;
    let result = (|| -> Result<(Jobs, Jobs, crate::l1::Planned)> {
        // A head's block's tiles `from..from + n` of `between`, read to or written from `slot`.
        let row = |h: usize, b: usize| (h * nb + b) * BLOCK;
        let push = |job: &mut crate::tensor::Job,
                    kernel: &Step,
                    [read, write]: [&'static str; 2],
                    gather: Vec<[u32; 8]>,
                    scatter: Vec<[u32; 8]>| {
            let half = Some((job.len() / 3 % 2) as u8);
            let Step::Kernel {
                roles,
                init,
                mop,
                loops,
                ..
            } = kernel
            else {
                unreachable!("a kernel step")
            };
            job.push(Step::List {
                what: read,
                entries: gather,
            });
            job.push(Step::Kernel {
                roles: roles.clone(),
                init: init.clone(),
                mop: mop.clone(),
                loops: loops.clone(),
                half,
            });
            job.push(Step::List {
                what: write,
                entries: scatter,
            });
        };

        let items = vh * nb;
        let wide_units = units.max(1).min(items);
        let mut wide: Jobs = vec![Vec::new(); wide_units];
        for item in 0..items {
            // A head's blocks in a row: a unit runs one head's programs (its column of `g`), or two.
            let (h, b) = (item / nb, item % nb);
            let u = item * wide_units / items;
            let steps = raw_kernels([kt, vt_full], (h % 32) as u32, route, fidelity)?;
            let (r0, k_head) = (b * BLOCK, h / groups);
            let mut gather: Vec<[u32; 8]> = Vec::new();
            for (t, to, what) in [(q, raw.q_raw, "a block's Q"), (k, raw.k_raw, "a block's K")] {
                gather.extend(read_run(t, [r0, k_head * kd], [BLOCK, kd], kt, to, what)?);
            }
            gather.extend(read_run(
                v,
                [r0, h * vd_full],
                [BLOCK, vd_full],
                vt_full,
                raw.v_raw,
                "a block's V",
            )?);
            let g_col0 = h / 32 * 32;
            let w = (vh - g_col0).min(BLOCK);
            for (t, to, what) in [
                (g, raw.g_tile, "a block's g"),
                (beta, raw.beta_tile, "a block's beta"),
            ] {
                gather.extend(read_run(t, [r0, g_col0], [BLOCK, w], 1, to, what)?);
            }
            let to = |from: usize, n: usize, slot: u64, what: &str| {
                write_run(
                    &between,
                    [row(h, b), 32 * from],
                    [BLOCK, 32 * n],
                    slot,
                    what,
                )
            };
            for (n, kernel) in steps[..WIDE_KERNELS].iter().enumerate() {
                // Each result once its kernel has packed it, so that it is written out before the
                // next item's kernels come round to its slot.
                let scatter = match n {
                    0 => to(z.gamma(), 1, raw.inner.gamma, "a block's gamma")?.to_vec(),
                    5 => to(z.qg(), kt, raw.inner.qg, "a block's Qg")?.to_vec(),
                    9 => to(z.p(), 1, raw.inner.p, "a block's P")?.to_vec(),
                    10 => to(z.kdt(), kt, raw.inner.kdt, "a block's Kd^T")?.to_vec(),
                    11 => to(0, kt + vt_full, raw.inner.w, "a block's W and U")?.to_vec(),
                    _ => Vec::new(),
                };
                push(
                    &mut wide[u],
                    kernel,
                    ["delta rule wide gather", "delta rule wide scatter"],
                    std::mem::take(&mut gather),
                    scatter,
                );
            }
        }
        for job in &mut wide {
            crate::tensor::share_semaphore_init(job);
        }

        let wide_planned = crate::l1::take_planned();
        let steps = recurrence_kernels([kt, vt], route, fidelity);
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(wide_planned);
        let steps = steps?;
        let mut jobs: Jobs = Vec::with_capacity(vh * split);
        for (h, sj) in (0..vh).flat_map(|h| (0..split).map(move |j| (h, j))) {
            let c_off = sj * vd;
            let from = |b: usize, first: usize, n: usize, to: u64| {
                read_run(
                    &between,
                    [row(h, b), 32 * first],
                    [BLOCK, 32 * n],
                    n,
                    to,
                    "a block's wide results",
                )
            };
            // Block `b`'s operands, by the kernel of the block before (or of its own) whose gather
            // reads them: the kernel running then is past them.
            let w = |b| from(b, 0, kt, at.w);
            let u = |b| from(b, z.u() + sj * vt, vt, at.u);
            let qg = |b| from(b, z.qg(), kt, at.qg);
            let p = |b| from(b, z.p(), 1, at.p);
            let kdt = |b| from(b, z.kdt(), kt, at.kdt);
            let gamma = |b| from(b, z.gamma(), 1, at.gamma);
            let mut job = Vec::with_capacity(3 * steps.len() * nb);
            for b in 0..nb {
                let next = b + 1 < nb;
                for (n, kernel) in steps.iter().enumerate() {
                    let mut gather: Vec<[u32; 8]> = Vec::new();
                    match n {
                        0 if b == 0 => {
                            gather.extend(read_run(
                                s,
                                [h * kd, c_off],
                                [kd, vd],
                                vt,
                                at.s,
                                "a head's state",
                            )?);
                            for part in [w(0)?, u(0)?, qg(0)?, p(0)?, kdt(0)?, gamma(0)?] {
                                gather.extend(part);
                            }
                        }
                        0 => gather.extend(kdt(b)?),
                        1 if b > 0 => gather.extend(gamma(b)?),
                        2 if next => gather.extend(w(b + 1)?),
                        3 if next => gather.extend(u(b + 1)?),
                        4 if next => {
                            gather.extend(qg(b + 1)?);
                            gather.extend(p(b + 1)?);
                        }
                        _ => {}
                    }
                    let mut scatter: Vec<[u32; 8]> = Vec::new();
                    if n == 2 {
                        scatter.extend(write_run(
                            &out,
                            [b * BLOCK, h * vd_full + c_off],
                            [BLOCK, vd],
                            at.o,
                            "a block's token-major output",
                        )?);
                    }
                    if n + 1 == steps.len() && !next {
                        scatter.extend(write_rows(
                            s_to,
                            [h * kd, c_off],
                            [kd, vd],
                            at.s,
                            "a head's state written",
                        )?);
                    }
                    push(
                        &mut job,
                        kernel,
                        [
                            "delta rule recurrence gather",
                            "delta rule recurrence scatter",
                        ],
                        gather,
                        scatter,
                    );
                }
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        Ok((wide, jobs, planned))
    })();
    match result {
        Ok((wide, jobs, recurrence_planned)) => {
            let wide_desc =
                crate::graph::OpDesc::new("delta_wy_wide", [q, k, v, g, beta], [&between]);
            let desc =
                crate::graph::OpDesc::new("delta_wy_recurrence", [s, &between], [&out, s_to]);
            Ok(SplitWork {
                wide,
                wide_desc,
                recurrence: Work { desc, out, jobs },
                recurrence_planned,
                fresh,
                between,
            })
        }
        Err(e) => {
            for t in [&out, &between].into_iter().chain(&fresh) {
                alloc.free(&t.placement);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;

    fn to_tile(vals: &[f32; 1024]) -> Vec<u32> {
        let mut t = vec![0u32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let face = (r / 16) * 2 + (c / 16);
                t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
            }
        }
        t
    }

    fn from_tile(t: &[u32]) -> [f32; 1024] {
        let mut v = [0f32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let face = (r / 16) * 2 + (c / 16);
                v[r * 32 + c] = f32::from_bits(t[face * 256 + (r % 16) * 16 + (c % 16)]);
            }
        }
        v
    }

    #[test]
    fn prep_g_beta_and_decay_masks_match_host_formula() {
        let mut g_in = [0f32; 1024];
        let mut b_in = [0f32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                let s = ((r * 37 + c * 17) as f32) * 0.013;
                g_in[r * 32 + c] = -0.02 - (s.sin().abs() * 0.08);
                b_in[r * 32 + c] = 0.05 + (s.cos().abs() * 0.9);
            }
        }
        for col in [0u32, 1, 7, 15, 16, 23, 31] {
            let mut m = Vector::new();
            m.put_tile(sk::A_ROW as usize, &to_tile(&g_in));
            m.put_tile(sk::B_ROW as usize, &to_tile(&b_in));
            m.run(&prep_g_beta_code(col, false).expand()).unwrap();
            let got_beta = from_tile(&m.tile(sk::B_ROW as usize));
            let got_scan = from_tile(&m.tile(G_SCAN_ROW as usize));
            let got_grow = from_tile(&m.tile(sk::OUT_ROW as usize));
            let got_gamma = from_tile(&m.tile(sk::C_ROW as usize));
            let got_tail = from_tile(&m.tile(sk::SPILL_ROW as usize));

            let mut big_g = [0f32; 32];
            let mut acc = 0.0f32;
            for r in 0..32 {
                acc += g_in[r * 32 + col as usize];
                big_g[r] = acc;
            }
            for r in 0..32 {
                for c in 0..32 {
                    let i = r * 32 + c;
                    assert_eq!(
                        got_beta[i].to_bits(),
                        b_in[r * 32 + col as usize].to_bits(),
                        "col {col} beta[{r},{c}]"
                    );
                    assert!(
                        (got_scan[i] - big_g[r]).abs() <= 1e-6 * (1.0 + big_g[r].abs()),
                        "col {col} scan[{r},{c}]: {} vs {}",
                        got_scan[i],
                        big_g[r]
                    );
                    assert!(
                        (got_grow[i] - big_g[r].exp()).abs() <= 1e-6 * (1.0 + big_g[r].exp()),
                        "col {col} grow[{r},{c}]"
                    );
                    assert!(
                        (got_gamma[i] - big_g[31].exp()).abs() <= 1e-6 * (1.0 + big_g[31].exp()),
                        "col {col} gamma[{r},{c}]"
                    );
                    let want_tail = (big_g[31] - big_g[r]).exp();
                    assert!(
                        (got_tail[i] - want_tail).abs() <= 1e-6 * (1.0 + want_tail.abs()),
                        "col {col} tail[{r},{c}]"
                    );
                }
            }

            if col == 7 {
                let mut m2 = Vector::new();
                m2.put_tile(sk::A_ROW as usize, &m.tile(G_SCAN_ROW as usize));
                m2.run(&decay_masks_code(false).expand()).unwrap();
                let got_strict = from_tile(&m2.tile(sk::OUT_ROW as usize));
                let got_lower = from_tile(&m2.tile(sk::C_ROW as usize));
                for r in 0..32 {
                    for c in 0..32 {
                        let i = r * 32 + c;
                        let e = (big_g[r] - big_g[c]).exp();
                        if r > c {
                            assert!(
                                (got_strict[i] - e).abs() <= 1e-6 * (1.0 + e),
                                "strict[{r},{c}]: {} vs {e}",
                                got_strict[i]
                            );
                        } else {
                            assert_eq!(got_strict[i].to_bits(), 0, "strict[{r},{c}] must be +0");
                        }
                        if r >= c {
                            assert!(
                                (got_lower[i] - e).abs() <= 1e-6 * (1.0 + e),
                                "lower[{r},{c}]: {} vs {e}",
                                got_lower[i]
                            );
                        } else {
                            assert_eq!(got_lower[i].to_bits(), 0, "lower[{r},{c}] must be +0");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn raw_kernel_roles_fit_program_cache() {
        let steps = build_raw_kernels([4, 2], 7, SrcRoute::Tf32FromFp32, Fidelity::HiFi4)
            .expect("build_raw_kernels [4, 2]");
        for (si, step) in steps.iter().enumerate() {
            if let Step::Kernel { roles, .. } = step {
                for (ti, role) in roles.iter().enumerate() {
                    if !role.is_empty() {
                        assert!(
                            crate::program_cache::admitted(role.len()),
                            "raw kernel step {si} role {ti} has {} words, exceeds program cache half",
                            role.len()
                        );
                    }
                }
            }
        }
    }
}
