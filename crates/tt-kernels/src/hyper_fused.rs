//! Fused L1-resident hyper-connection residual boundary ops (Slice 2 of the prefill co-design
//! plan):
//!
//! 1. [`hyper_write_norm`]: fuses `x_next = x + w_s * y` (`hyper::write`) and `xn = norm(x_next) *
//!    scale` (`rms_norm_grouped`) per `(tile_row, stream)`. Keeps `x_next[0..ht]` wholly in L1
//!    across Phase 0 -> Phase 1 (zero GDDR read-back of `x_next`), accumulating `sum_sq` in `Dst`
//!    (`ACC_ROW = 320`) in exact tile order so `rms` matches `rms_norm_grouped` bit for bit.
//! 2. [`hyper_read_mix`]: fuses `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`. Holds the
//!    unit's column block of `W_up` for ALL `S` streams in L1 across all tile rows in the unit's
//!    row group, keeping `m_low`, `logits`, and the running sum wholly in L1 across `s = 0..S`
//!    (zero GDDR writes or read-backs of `m` or `gated`).
//!
//! Zero `tt-isa` or `tt-firmware` changes.

use std::collections::HashMap;
use std::sync::Arc;

use tt_isa::backend::{self, set_gpr, Before};
use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use crate::code::Loop;
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units, unpack_datums_to_dst_gpr,
};
use crate::graph::OpDesc;
use crate::l1::{Placed, Requirements};
use crate::matmul::{self, Fidelity, LiveRows, MatmulSemaphores, Out, PackLayout, SrcRoute};
use crate::sfpu::kernel::{bias_row, SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::ops::kind_sfpu;
use crate::sfpu::reduce::{self, Axis, ReduceOp};
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Layout, Result, Step, TensorError};

/// `Dst` row region holding the running sum-of-squares tile in Phase 0 of [`hyper_write_norm`].
/// Disjoint from `A_ROW` (0..64), `B_ROW` (64..128), `OUT_ROW` (128..192), `C_ROW` (192..256),
/// and `SPILL_ROW` (256..320); well inside 32-bit `Dst`'s 512 rows.
const ACC_ROW: u32 = 320;

/// GPRs for fused hyper-connection SFPU roles (disjoint from `datapath::SCRATCH_GPR` and matmul).
const A_GPR: u32 = 32;
const B_GPR: u32 = 33;
const B_FACE1_GPR: u32 = 34;
const C_GPR: u32 = 35;
const UNPACK_STRIDE_GPR: u32 = 36;
const OUT_GPR: u32 = 37;
const PACK_STRIDE_GPR: u32 = 38;

/// Gate-only negative control bitmasks.
static WRITE_NORM_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static READ_MIX_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_hyper_write_norm(skip_w: bool, skip_scale: bool) {
    let bits = u8::from(skip_w) | (u8::from(skip_scale) << 1);
    WRITE_NORM_PROBE.store(bits, std::sync::atomic::Ordering::Relaxed);
}

#[doc(hidden)]
pub fn probe_hyper_read_mix(skip_sigmoid: bool, drop_last_stream: bool) {
    let bits = u8::from(skip_sigmoid) | (u8::from(drop_last_stream) << 1);
    READ_MIX_PROBE.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// Multi-output work returned by [`hyper_write_norm`].
pub struct WriteNormWork {
    pub x_next: DramTensor,
    pub xn: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
}

/// Single-output work returned by [`hyper_read_mix`].
pub struct ReadMixWork {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
}

/// Pick the largest power-of-2 strip width in `1..=max_bw` fitting `budget`.
fn pick_pow2_bw(max_bw: usize, fixed: u64, per_tile: u64, budget: u64) -> Option<usize> {
    let mut bw = 1usize << max_bw.max(1).ilog2();
    loop {
        if fixed + bw as u64 * per_tile <= budget {
            return Some(bw);
        }
        if bw == 1 {
            return None;
        }
        bw /= 2;
    }
}

/// Whether [`hyper_write_norm`] fits the current L1 arena.
pub fn write_norm_fits(h_cols: usize, streams: usize) -> bool {
    if streams == 0 || streams > 32 || h_cols == 0 || h_cols % 32 != 0 {
        return false;
    }
    let ht = h_cols / 32;
    let arena_len = crate::l1::arena().len();
    let fixed = (ht + 2) as u64 * TILE_SLOT + 512;
    pick_pow2_bw(ht.min(8), fixed, 3 * TILE_SLOT, arena_len).is_some()
}

/// Whether [`hyper_read_mix`] fits the current L1 arena.
pub fn read_mix_fits(h_cols: usize, r_cols: usize, streams: usize, w_fmt: TileFormat) -> bool {
    if streams == 0 || h_cols == 0 || h_cols % 32 != 0 || r_cols == 0 || r_cols % 32 != 0 {
        return false;
    }
    let ht = h_cols / 32;
    let rt = r_cols / 32;
    let b_slot = w_fmt.slot_bytes();
    let arena_len = crate::l1::arena().len();
    let fixed = rt as u64 * TILE_SLOT + 512;
    let per_col = streams as u64 * rt as u64 * b_slot + 3 * TILE_SLOT;
    pick_pow2_bw(ht.min(4), fixed, per_col, arena_len).is_some()
}

/// Build a `READ_RUN` record reading `count` consecutive tiles from tile `first` of `t` into `at`.
fn read_run(t: &DramTensor, first: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    let enc = t.tensor_ref().encode();
    vec![
        [
            record::READ_RUN,
            first as u32,
            count as u32,
            at as u32,
            0,
            t.grid()[1] as u32,
            0,
            0,
        ],
        enc[0],
        enc[1],
    ]
}

/// Build `op::WRITE` entries writing `count` consecutive tiles from `at` into `t` starting at `(tr, col0)`.
fn write_tiles(t: &DramTensor, tr: usize, col0: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    let ports = tt_isa::dram::PORTS as u32;
    (0..count)
        .map(|k| {
            let to = t.tile(tr, col0 + k);
            [
                op::WRITE,
                to.channel().index() as u32,
                k as u32 % ports,
                (to.offset() + TILE_DATA) as u32,
                (at + k as u64 * TILE_SLOT + TILE_DATA) as u32,
                4096,
                0,
                0,
            ]
        })
        .collect()
}

/// Phase 0 math for one tile: `x_next = A + B * C` stored at `OUT_ROW`, and `sum_sq` accumulated
/// into `ACC_ROW` in exact tile order (`first` overwrites `ACC_ROW`, later tiles add).
pub(crate) fn write_sum_sq_math(first: bool, skip_w: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        if !skip_w {
            p.load(LReg::L2, Format::Fp32, C_ROW + o);
            p.mul(LReg::L1, LReg::L2, LReg::L1);
        }
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        p.mul(LReg::L2, LReg::L2, LReg::L3);
        if first {
            p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
        } else {
            p.load(LReg::L4, Format::Fp32, ACC_ROW + o);
            p.add(LReg::L4, LReg::L3, LReg::L4);
            p.store(LReg::L4, Format::Fp32, ACC_ROW + o);
        }
    });
    p.finish_code()
}

/// Phase 0 final reduction: copies `ACC_ROW` to `OUT_ROW`, folds across columns, and computes
/// `sqrt(sum / h_cols + eps)` in exact `rms_norm_grouped` order.
pub(crate) fn finish_rms_math(h_cols: usize, eps: f32, live_rows: u32) -> crate::code::Code {
    let mut cp = Program::new();
    cp.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, ACC_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    let mut ins = cp.finish_code().expand();
    ins.extend(reduce::finish_rows(ReduceOp::Sum, Axis::Cols, live_rows));
    ins.extend(norm::statistic_of(
        h_cols,
        Statistic::Rms { eps },
        live_rows,
    ));
    crate::code::Code::plain(ins)
}

/// Phase 1 math for one tile: `OUT = (A / C) * row_broadcast(B)`, matching
/// `ops::code_for(DIV, Broadcast::Col)` followed by `ops::code_for(MUL, Broadcast::Row)` bit for bit.
pub(crate) fn norm_scale_math(skip_scale: bool) -> crate::code::Code {
    let mut div_p = Program::new();
    sfpu::ops::binary_constants(&mut div_p, kind_sfpu::DIV, [0.0; 2]);
    div_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, C_ROW + o);
        sfpu::ops::scale_large_divisor(p, LReg::L0, LReg::L1, LReg::L3, LReg::L4);
        p.recip(LReg::L1, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        sfpu::ops::divide(
            p,
            LReg::L0,
            LReg::L1,
            LReg::L2,
            LReg::L5,
            LReg::L3,
            LReg::L4,
            LReg::L7,
        );
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
    });
    let code = div_p.finish_code();
    if skip_scale {
        return code;
    }
    let mut mul_p = Program::with_policy(LoopPolicy::Unrolled);
    mul_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, OUT_ROW + o);
        p.load(LReg::L1, Format::Fp32, bias_row(o / 4) + (o & 2));
        p.mul(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    code.then(mul_p.finish_code())
}

/// Roles for Phase 0 strip (`j0..j0+cols`, optionally finalizing `stat_slot` when `finalize`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn phase0_roles(
    x_at: u64,
    y_at: u64,
    w_at: u64,
    stat_at: u64,
    cols: usize,
    stream: u32,
    first_strip: bool,
    finalize: Option<(usize, f32, u32)>,
    sems: SfpuSemaphores,
    skip_w: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, x_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(x_at)));
    set(&mut unpack, B_GPR, back(tile_base_units(y_at)));
    set(&mut unpack, C_GPR, tile_base_units(w_at));

    let mut unpack_loops = Vec::new();
    // Tile 0 (if `first_strip`, unpack `w_at` once into `C_ROW`).
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    if first_strip {
        unpack.extend(unpack_datums_to_dst_gpr(
            C_GPR,
            None,
            crate::datapath::TILE_DATUMS,
            C_ROW,
        ));
    }
    unpack.extend(unpack_datums_to_dst_gpr(
        A_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        A_ROW,
    ));
    unpack.extend(unpack_datums_to_dst_gpr(
        B_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        B_ROW,
    ));
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    if cols > 1 {
        let blk = unpack.len() as u32;
        unpack.extend(sync::take(sems.free, Before::UNPACKER));
        unpack.extend(unpack_datums_to_dst_gpr(
            A_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            A_ROW,
        ));
        unpack.extend(unpack_datums_to_dst_gpr(
            B_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            B_ROW,
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
        unpack_loops.push(Loop {
            start: blk,
            len: unpack.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let body_first = write_sum_sq_math(true, skip_w);
    let body_next = write_sum_sq_math(false, skip_w);

    // Tile 0.
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    if first_strip {
        let mut bp = Program::with_policy(LoopPolicy::Unrolled);
        bp.broadcast_col(C_ROW, stream);
        math.extend(bp.finish());
    }
    let b0 = if first_strip { &body_first } else { &body_next };
    let at0 = math.len() as u32;
    math.extend_from_slice(&b0.ins);
    math_loops.extend(b0.loops.iter().map(|l| Loop {
        start: l.start + at0,
        ..*l
    }));
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));

    if cols > 1 {
        let blk = math.len() as u32;
        math.extend(sync::take(sems.unpacked, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&body_next.ins);
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
        math_loops.push(Loop {
            start: blk,
            len: math.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
        math_loops.extend(body_next.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
    }

    if let Some((h_cols, eps, live_rows)) = finalize {
        let fin = finish_rms_math(h_cols, eps, live_rows);
        math.extend(sync::take(sems.free, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&fin.ins);
        math_loops.extend(fin.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    }

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(&mut pack, OUT_GPR, back(pack_dest_units(x_at + TILE_DATA)));
    let p_blk = pack.len() as u32;
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
        tt_isa::tile::L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![Loop {
        start: p_blk,
        len: pack.len() as u32 - p_blk,
        count: cols as u32,
    }];
    if finalize.is_some() {
        set(&mut pack, OUT_GPR, pack_dest_units(stat_at + TILE_DATA));
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst_gpr_as(
            OUT_GPR,
            None,
            OUT_ROW,
            tt_isa::tile::L1Format::Fp32,
        ));
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("hyper_write_norm p0 role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Roles for Phase 1 strip: `(x_buf / broadcast_col0(stat_slot)) * row_broadcast(scale)` -> `out_at`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn phase1_roles(
    x_at: u64,
    scale_at: u64,
    stat_at: u64,
    out_at: u64,
    cols: usize,
    sems: SfpuSemaphores,
    skip_scale: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, x_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(x_at)));
    set(&mut unpack, B_GPR, back(tile_base_units(scale_at)));
    set(
        &mut unpack,
        B_FACE1_GPR,
        back(tile_base_units(scale_at + 4 * 256)),
    );
    set(&mut unpack, C_GPR, tile_base_units(stat_at));

    let unpack_scale = |u: &mut Vec<Instruction>| {
        for (face, gpr) in [(0, B_GPR), (1, B_FACE1_GPR)] {
            for r in 0..4 {
                let step = if r == 0 {
                    Some(UNPACK_STRIDE_GPR)
                } else {
                    None
                };
                u.extend(unpack_datums_to_dst_gpr(
                    gpr,
                    step,
                    16,
                    B_ROW + 4 * face + r,
                ));
            }
        }
    };

    // Tile 0 unpacks `stat_at` once into `C_ROW`.
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack.extend(unpack_datums_to_dst_gpr(
        C_GPR,
        None,
        crate::datapath::TILE_DATUMS,
        C_ROW,
    ));
    unpack.extend(unpack_datums_to_dst_gpr(
        A_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        A_ROW,
    ));
    unpack_scale(&mut unpack);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

    let mut unpack_loops = Vec::new();
    if cols > 1 {
        let blk = unpack.len() as u32;
        unpack.extend(sync::take(sems.free, Before::UNPACKER));
        unpack.extend(unpack_datums_to_dst_gpr(
            A_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            A_ROW,
        ));
        unpack_scale(&mut unpack);
        unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
        unpack_loops.push(Loop {
            start: blk,
            len: unpack.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = norm_scale_math(skip_scale);
    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let mut bp = Program::with_policy(LoopPolicy::Unrolled);
    bp.broadcast_col0(C_ROW);
    math.extend(bp.finish());
    let at0 = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + at0,
        ..*l
    }));
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    if cols > 1 {
        let blk = math.len() as u32;
        math.extend(sync::take(sems.unpacked, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&body.ins);
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
        math_loops.push(Loop {
            start: blk,
            len: math.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
        math_loops.extend(body.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
    }

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(
        &mut pack,
        OUT_GPR,
        back(pack_dest_units(out_at + TILE_DATA)),
    );
    let p_blk = pack.len() as u32;
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
        tt_isa::tile::L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![Loop {
        start: p_blk,
        len: pack.len() as u32 - p_blk,
        count: cols as u32,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("hyper_write_norm p1 role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Fused L1-resident `x_next = x + w_s * y`, `xn = norm(x_next) * scale` across all tile rows
/// and streams.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hyper_write_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    y: &DramTensor,
    w: &DramTensor,
    scale: &DramTensor,
    streams: usize,
    eps: f32,
    units: usize,
) -> Result<WriteNormWork> {
    x.expect("hyper_write_norm x", Elem::F32)?;
    y.expect("hyper_write_norm y", Elem::F32)?;
    w.expect("hyper_write_norm w", Elem::F32)?;
    scale.expect("hyper_write_norm scale", Elem::F32)?;

    let (t_rows, width) = (x.rows, x.cols);
    if streams == 0
        || streams > 32
        || width == 0
        || width % streams != 0
        || (width / streams) % 32 != 0
        || y.rows != t_rows
        || y.cols != width / streams
        || w.rows != t_rows
        || w.cols != streams
        || scale.rows != 1
        || scale.cols != width
    {
        return Err(TensorError::Shape(format!(
            "hyper_write_norm shape mismatch: x=[{t_rows},{width}] y=[{},{}] w=[{},{}] scale=[{},{}] S={streams}",
            y.rows, y.cols, w.rows, w.cols, scale.rows, scale.cols
        )));
    }
    let h_cols = width / streams;
    let ht = h_cols / 32;
    let mt = t_rows.div_ceil(32);

    let arena = crate::l1::arena();
    let fixed = (ht + 2) as u64 * TILE_SLOT + 512;
    let bw = pick_pow2_bw(ht.min(8), fixed, 3 * TILE_SLOT, arena.len()).ok_or_else(|| {
        TensorError::Shape(format!(
            "hyper_write_norm: H={h_cols} does not fit {}-byte arena",
            arena.len()
        ))
    })?;

    // Separate semaphore triplets for Phase 0 and Phase 1 guarantee `execution_groups` cleanly
    // flushes between Phase 0 and Phase 1 (and between consecutive `(tr, s)` jobs on the same unit).
    let mut req = Requirements::new(2);
    let x_r = req.scratch("hc_wn x_buf", ht as u64 * TILE_SLOT, 64, 0..2);
    let y_r = req.scratch("hc_wn y_ring", bw as u64 * TILE_SLOT, 64, 0..2);
    let w_r = req.scratch("hc_wn w_slot", TILE_SLOT, 64, 0..1);
    let stat_r = req.scratch("hc_wn stat_slot", TILE_SLOT, 64, 0..2);
    // Double-buffer `out_ring` in Phase 1 so NC writes of strip `s` overlap compute of strip `s+1`.
    let out_r = req.scratch("hc_wn out_ring", 2 * bw as u64 * TILE_SLOT, 64, 1..2);
    let p0_u = req.semaphore("hc_wn p0 unpacked", 0, 0..2);
    let p0_c = req.semaphore("hc_wn p0 computed", 0, 0..2);
    let p0_f = req.semaphore("hc_wn p0 free", 1, 0..2);
    let p1_u = req.semaphore("hc_wn p1 unpacked", 0, 0..2);
    let p1_c = req.semaphore("hc_wn p1 computed", 0, 0..2);
    let p1_f = req.semaphore("hc_wn p1 free", 1, 0..2);

    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(format!("hyper_write_norm L1 plan: {e}")))?;
    let x_buf = plan.addr(x_r);
    let y_ring = plan.addr(y_r);
    let w_slot = plan.addr(w_r);
    let stat_slot = plan.addr(stat_r);
    let out_ring = plan.addr(out_r);
    let p0_sems = SfpuSemaphores {
        unpacked: plan.semaphore(p0_u),
        computed: plan.semaphore(p0_c),
        free: plan.semaphore(p0_f),
    };
    let p1_sems = SfpuSemaphores {
        unpacked: plan.semaphore(p1_u),
        computed: plan.semaphore(p1_c),
        free: plan.semaphore(p1_f),
    };
    let p0_init = vec![
        (p0_sems.unpacked, 0, 15),
        (p0_sems.computed, 0, 15),
        (p0_sems.free, 1, 15),
    ];
    let p1_init = vec![
        (p1_sems.unpacked, 0, 15),
        (p1_sems.computed, 0, 15),
        (p1_sems.free, 1, 15),
    ];
    let _ = Placed::new(Arc::new(req), plan, 0);

    let probe = WRITE_NORM_PROBE.load(std::sync::atomic::Ordering::Relaxed);
    let skip_w = probe & 1 != 0;
    let skip_scale = probe & 2 != 0;

    // Pre-build Phase 0 kernels keyed by `(stream, j0, cols, live_rows_opt)`.
    // Most jobs share `live_rows = 32`; only the last tile row if ragged has `< 32`.
    type CachedRoles = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<Loop>; 3]>);
    let mut p0_cache: HashMap<(u32, usize, usize, Option<u32>), CachedRoles> = HashMap::new();
    let mut p1_cache: HashMap<(usize, usize, usize), CachedRoles> = HashMap::new();

    let x_next = DramTensor::alloc_elem(alloc, t_rows, width, Elem::F32)?;
    let xn = match DramTensor::alloc_elem(alloc, t_rows, width, Elem::F32) {
        Ok(t) => t,
        Err(e) => {
            alloc.free(&x_next.placement);
            return Err(e);
        }
    };

    let items = mt * streams;
    let units = units.max(1).min(items);
    let mut per_unit: Vec<Job> = vec![Vec::new(); units];
    let x_ct = x.grid()[1];
    let y_ct = y.grid()[1];
    let sc_ct = scale.grid()[1];

    for item in 0..items {
        // Group consecutive `tr` on the same stream `s` so Phase 0 role programs repeat cleanly.
        let s = item / mt;
        let tr = item % mt;
        let u = item * units / items;
        let job = &mut per_unit[u];
        let live_rows = (t_rows - tr * 32).min(32) as u32;

        // --- Phase 0: write `x_next` -> `x_buf` + GDDR, reduce `sum_sq` -> `stat_slot`. ---
        let mut j0 = 0;
        while j0 < ht {
            let cols = bw.min(ht - j0);
            let first = j0 == 0;
            let last = j0 + cols == ht;
            let fin = last.then_some((h_cols, eps, live_rows));
            let key = (
                if first { s as u32 } else { u32::MAX },
                j0,
                cols,
                last.then_some(live_rows),
            );
            let (roles, loops) = match p0_cache.get(&key) {
                Some(v) => (v.0.clone(), v.1.clone()),
                None => {
                    let (r, l) = phase0_roles(
                        x_buf + j0 as u64 * TILE_SLOT,
                        y_ring,
                        w_slot,
                        stat_slot,
                        cols,
                        s as u32,
                        first,
                        fin,
                        p0_sems,
                        skip_w,
                    )?;
                    let pair = (Arc::new(r), Arc::new(l));
                    p0_cache.insert(key, pair.clone());
                    pair
                }
            };
            let mut gather = Vec::new();
            if first {
                let wt = w.tile(tr, 0);
                gather.push([
                    op::READ,
                    wt.channel().index() as u32,
                    0,
                    wt.offset() as u32,
                    w_slot as u32,
                    wt.len() as u32,
                    0,
                    0,
                ]);
            }
            gather.extend(read_run(
                x,
                tr * x_ct + s * ht + j0,
                cols,
                x_buf + j0 as u64 * TILE_SLOT,
            ));
            gather.extend(read_run(y, tr * y_ct + j0, cols, y_ring));
            let scatter = write_tiles(
                &x_next,
                tr,
                s * ht + j0,
                cols,
                x_buf + j0 as u64 * TILE_SLOT,
            );
            job.push(Step::List {
                what: "hc_wn p0 read",
                entries: gather,
            });
            job.push(Step::Kernel {
                roles,
                init: p0_init.clone(),
                mop: Box::new([None; 3]),
                loops,
                half: None,
            });
            job.push(Step::List {
                what: "hc_wn p0 write x_next",
                entries: scatter,
            });
            j0 += cols;
        }

        // --- Phase 1: normalize `x_buf` using `stat_slot` * `scale` -> `xn` (0 GDDR reads of `x_next`). ---
        let mut j0 = 0;
        let mut strip = 0;
        while j0 < ht {
            let cols = bw.min(ht - j0);
            let out_at = out_ring + (strip % 2) as u64 * bw as u64 * TILE_SLOT;
            let key = (j0, cols, strip % 2);
            let (roles, loops) = match p1_cache.get(&key) {
                Some(v) => (v.0.clone(), v.1.clone()),
                None => {
                    let (r, l) = phase1_roles(
                        x_buf + j0 as u64 * TILE_SLOT,
                        y_ring,
                        stat_slot,
                        out_at,
                        cols,
                        p1_sems,
                        skip_scale,
                    )?;
                    let pair = (Arc::new(r), Arc::new(l));
                    p1_cache.insert(key, pair.clone());
                    pair
                }
            };
            let gather = read_run(scale, s * ht + j0, cols, y_ring);
            debug_assert!(sc_ct >= (s + 1) * ht);
            let scatter = write_tiles(&xn, tr, s * ht + j0, cols, out_at);
            job.push(Step::List {
                what: "hc_wn p1 read scale",
                entries: gather,
            });
            job.push(Step::Kernel {
                roles,
                init: p1_init.clone(),
                mop: Box::new([None; 3]),
                loops,
                half: None,
            });
            job.push(Step::List {
                what: "hc_wn p1 write xn",
                entries: scatter,
            });
            j0 += cols;
            strip += 1;
        }
    }

    let desc = OpDesc::new("hyper_write_norm", [x, y, w, scale], [&x_next, &xn]);
    Ok(WriteNormWork {
        x_next,
        xn,
        jobs: per_unit,
        desc,
    })
}

/// Math program for [`hyper_read_mix`] accumulation:
/// `g = sigmoid(A) * B` (+ `C` if `add_prev`, * `inv_s` if `Some(inv_s)`).
pub(crate) fn mix_accum_math(
    add_prev: bool,
    inv_s: Option<f32>,
    skip_sigmoid: bool,
    drop_this: bool,
) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        if drop_this {
            if add_prev {
                p.load(LReg::L2, Format::Fp32, C_ROW + o);
            } else {
                p.loadi_bits(LReg::L2, 0);
            }
        } else {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            if skip_sigmoid {
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L0, LReg::L1, LReg::L2);
            } else {
                sfpu::ops::sigmoid_program(p, SPILL_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L7, LReg::L1, LReg::L2);
            }
            if add_prev {
                p.load(LReg::L0, Format::Fp32, C_ROW + o);
                p.add(LReg::L0, LReg::L2, LReg::L2);
            }
        }
        if let Some(inv) = inv_s {
            p.loadi(LReg::L3, inv);
            p.mul(LReg::L2, LReg::L3, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Roles for [`hyper_read_mix`] SFPU accumulation step.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn mix_accum_roles(
    logits_at: u64,
    xn_at: u64,
    acc_at: u64,
    cols: usize,
    add_prev: bool,
    inv_s: Option<f32>,
    sems: SfpuSemaphores,
    skip_sigmoid: bool,
    drop_this: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, logits_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(logits_at)));
    set(&mut unpack, B_GPR, back(tile_base_units(xn_at)));
    if add_prev {
        set(&mut unpack, C_GPR, back(tile_base_units(acc_at)));
    }
    let u_blk = unpack.len() as u32;
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack.extend(unpack_datums_to_dst_gpr(
        A_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        A_ROW,
    ));
    unpack.extend(unpack_datums_to_dst_gpr(
        B_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        B_ROW,
    ));
    if add_prev {
        unpack.extend(unpack_datums_to_dst_gpr(
            C_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            C_ROW,
        ));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let unpack_loops = vec![Loop {
        start: u_blk,
        len: unpack.len() as u32 - u_blk,
        count: cols as u32,
    }];
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = mix_accum_math(add_prev, inv_s, skip_sigmoid, drop_this);
    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let m_blk = math.len() as u32;
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    math_loops.push(Loop {
        start: m_blk,
        len: math.len() as u32 - m_blk,
        count: cols as u32,
    });
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + at,
        ..*l
    }));

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(
        &mut pack,
        OUT_GPR,
        back(pack_dest_units(acc_at + TILE_DATA)),
    );
    let p_blk = pack.len() as u32;
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
        tt_isa::tile::L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![Loop {
        start: p_blk,
        len: pack.len() as u32 - p_blk,
        count: cols as u32,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("hyper_read_mix sfpu role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Fused L1-resident `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hyper_read_mix(
    alloc: &mut DramAlloc,
    m_low: &DramTensor,
    w_up: &DramTensor,
    xn: &DramTensor,
    streams: usize,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<ReadMixWork> {
    let b_edge = route.packed_b().map_or(Elem::F32, Elem::Packed);
    m_low.expect("hyper_read_mix m_low", Elem::F32)?;
    w_up.expect("hyper_read_mix w_up", b_edge)?;
    xn.expect("hyper_read_mix xn", Elem::F32)?;

    if route.packed_a().is_some() {
        return Err(TensorError::Shape(
            "hyper_read_mix expects F32 m_low input".into(),
        ));
    }
    let (t_rows, r_cols) = (m_low.rows, m_low.cols);
    let width = xn.cols;
    if streams == 0
        || width == 0
        || width % streams != 0
        || (width / streams) % 32 != 0
        || r_cols == 0
        || r_cols % 32 != 0
        || xn.rows != t_rows
        || w_up.rows != r_cols
        || w_up.cols != width
    {
        return Err(TensorError::Shape(format!(
            "hyper_read_mix shape mismatch: m=[{t_rows},{r_cols}] w_up=[{},{}] xn=[{},{}] S={streams}",
            w_up.rows, w_up.cols, xn.rows, xn.cols
        )));
    }
    let h_cols = width / streams;
    let ht = h_cols / 32;
    let rt = r_cols / 32;
    let mt = t_rows.div_ceil(32);
    let b_slot = route.b_slot();
    let up_by_col = w_up.placement.layout() == Layout::ByColumn;

    let arena = crate::l1::arena();
    let fixed = rt as u64 * TILE_SLOT + 512;
    let per_col = streams as u64 * rt as u64 * b_slot + 3 * TILE_SLOT;
    // Choose largest power-of-2 `bw` in `1..=ht.min(4)` fitting L1 and program cache.
    let mut cand_bw = 1usize << ht.min(4).ilog2();
    let bw = loop {
        let room_ok = fixed + cand_bw as u64 * per_col <= arena.len();
        let cache_ok = if room_ok {
            let dummy = MatmulSemaphores {
                ready: tt_isa::sync::Semaphore::new(0).unwrap(),
                free: tt_isa::sync::Semaphore::new(1).unwrap(),
            };
            let outs: Vec<matmul::OutputTile> = (0..cand_bw)
                .map(|j| matmul::OutputTile {
                    pairs: (0..rt)
                        .map(|kk| (arena.base, arena.base + (j * rt + kk) as u64 * b_slot))
                        .collect(),
                    out: arena.base + j as u64 * TILE_SLOT + TILE_DATA,
                })
                .collect();
            let (roles, _) = matmul::matmul_kernel_as(
                &outs,
                dummy,
                route.src_formats(),
                fidelity,
                false,
                false,
                LiveRows::All,
                Out::Fp32,
                PackLayout::Tiles,
            );
            roles
                .iter()
                .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()))
        } else {
            false
        };
        if room_ok && cache_ok {
            break cand_bw;
        }
        if cand_bw == 1 {
            return Err(TensorError::Shape(format!(
                "hyper_read_mix: H={h_cols} R={r_cols} S={streams} does not fit {}-byte arena/cache",
                arena.len()
            )));
        }
        cand_bw /= 2;
    };

    let mut req = Requirements::new(3);
    let w_r = req.scratch(
        "hc_rm w_buf",
        streams as u64 * rt as u64 * bw as u64 * b_slot,
        64,
        0..3,
    );
    let m_r = req.scratch("hc_rm m_buf", rt as u64 * TILE_SLOT, 64, 1..3);
    let log_r = req.scratch("hc_rm logits", bw as u64 * TILE_SLOT, 64, 1..3);
    let xn_r = req.scratch("hc_rm xn_buf", bw as u64 * TILE_SLOT, 64, 2..3);
    let acc_r = req.scratch("hc_rm acc_buf", bw as u64 * TILE_SLOT, 64, 2..3);
    let mm_sems_r = MatmulSemaphores::declare(&mut req, 1..3);
    let sf_u = req.semaphore("hc_rm sf unpacked", 0, 1..3);
    let sf_c = req.semaphore("hc_rm sf computed", 0, 1..3);
    let sf_f = req.semaphore("hc_rm sf free", 1, 1..3);

    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(format!("hyper_read_mix L1 plan: {e}")))?;
    let w_buf = plan.addr(w_r);
    let m_buf = plan.addr(m_r);
    let logits_buf = plan.addr(log_r);
    let xn_buf = plan.addr(xn_r);
    let acc_buf = plan.addr(acc_r);
    let mm_sems = MatmulSemaphores::planned(&plan, mm_sems_r);
    let mm_init = vec![(mm_sems.ready, 0, 15), (mm_sems.free, 1, 15)];
    let sf_sems = SfpuSemaphores {
        unpacked: plan.semaphore(sf_u),
        computed: plan.semaphore(sf_c),
        free: plan.semaphore(sf_f),
    };
    let sf_init = vec![
        (sf_sems.unpacked, 0, 15),
        (sf_sems.computed, 0, 15),
        (sf_sems.free, 1, 15),
    ];
    let _ = Placed::new(Arc::new(req), plan, 0);

    let probe = READ_MIX_PROBE.load(std::sync::atomic::Ordering::Relaxed);
    let skip_sigmoid = probe & 1 != 0;
    let drop_last = probe & 2 != 0;
    let inv_s = 1.0f32 / streams as f32;

    // Partition columns into blocks of width `<= bw`, and rows into `row_groups` to fill `units`.
    let mut col_ranges = Vec::new();
    let mut j0 = 0;
    while j0 < ht {
        let cols = bw.min(ht - j0);
        col_ranges.push((j0, cols));
        j0 += cols;
    }
    let col_blocks = col_ranges.len();
    let units = units.max(1);
    let row_groups = (units / col_blocks).clamp(1, mt);
    let total_jobs = col_blocks * row_groups;
    let active_units = units.min(total_jobs);
    let mut per_unit: Vec<Job> = vec![Vec::new(); active_units];

    let out = DramTensor::alloc_elem(alloc, t_rows, h_cols, Elem::F32)?;
    let dummy_a = DramTensor {
        placement: m_low.placement.clone(),
        rows: 32,
        cols: r_cols,
        elem: Elem::F32,
        pad: std::cell::Cell::new(tensor::Pad::Zero),
    };
    let a_fmt = tt_isa::tile::L1Format::Fp32;
    let b_fmt = route
        .packed_b()
        .map_or(tt_isa::tile::L1Format::Fp32, |f| f.l1());
    let g_flags = record::GATHER_A_RESIDENT
        | ((rt as u32) << 8)
        | record::gather_a_format(a_fmt).expect("supported A format")
        | record::gather_b_format(b_fmt).expect("supported B format");
    let mut ra = dummy_a.tensor_ref();
    ra.first = 0;
    let ra_enc = ra.encode();
    let mut rb_enc = w_up.tensor_ref().encode();
    if up_by_col {
        rb_enc[0][4] |= record::REF_L1_BY_COLUMN;
    }

    // Pre-build matmul & SFPU kernels keyed by `(cols, s)` / `(cols, add_prev, is_last)`.
    let mut mm_cache = HashMap::new();
    let mut sf_cache = HashMap::new();
    for &(j0, cols) in &col_ranges {
        let _ = j0;
        for s in 0..streams {
            mm_cache.entry((cols, s)).or_insert_with(|| {
                let w_s = w_buf + (s * rt * cols) as u64 * b_slot;
                let outs: Vec<matmul::OutputTile> = (0..cols)
                    .map(|j| matmul::OutputTile {
                        pairs: (0..rt)
                            .map(|kk| {
                                let b_idx = if up_by_col {
                                    j * rt + kk
                                } else {
                                    kk * cols + j
                                };
                                (m_buf + kk as u64 * TILE_SLOT, w_s + b_idx as u64 * b_slot)
                            })
                            .collect(),
                        out: logits_buf + j as u64 * TILE_SLOT + TILE_DATA,
                    })
                    .collect();
                let (roles, mop) = matmul::matmul_kernel_as(
                    &outs,
                    mm_sems,
                    route.src_formats(),
                    fidelity,
                    false,
                    false,
                    LiveRows::All,
                    Out::Fp32,
                    PackLayout::Tiles,
                );
                (Arc::new(roles), mop)
            });
            let add_prev = s > 0;
            let is_last = s + 1 == streams;
            sf_cache
                .entry((cols, add_prev, is_last))
                .or_insert_with(|| {
                    let (roles, loops) = mix_accum_roles(
                        logits_buf,
                        xn_buf,
                        acc_buf,
                        cols,
                        add_prev,
                        is_last.then_some(inv_s),
                        sf_sems,
                        skip_sigmoid,
                        drop_last && is_last,
                    )
                    .expect("hyper_read_mix sfpu roles");
                    (Arc::new(roles), Arc::new(loops))
                });
        }
    }

    let m_ct = m_low.grid()[1];
    let xn_ct = xn.grid()[1];
    for (ci, &(j0, cols)) in col_ranges.iter().enumerate() {
        for rg in 0..row_groups {
            let tr_start = rg * mt / row_groups;
            let tr_end = (rg + 1) * mt / row_groups;
            if tr_start >= tr_end {
                continue;
            }
            let u = (ci * row_groups + rg) % active_units;
            let job = &mut per_unit[u];

            // Phase 0: read all `S` streams of `W_up[0..rt, s*ht + j0 .. +cols]` ONCE per job.
            let mut w_gather = Vec::with_capacity(streams * 5);
            for s in 0..streams {
                let w_s = w_buf + (s * rt * cols) as u64 * b_slot;
                w_gather.push([
                    record::GATHER,
                    g_flags,
                    0,
                    w_s as u32,
                    0,
                    1,
                    (s * ht + j0) as u32,
                    cols as u32,
                ]);
                w_gather.extend_from_slice(&ra_enc);
                w_gather.extend_from_slice(&rb_enc);
            }
            job.push(Step::List {
                what: "hc_rm load w_up",
                entries: w_gather,
            });

            for tr in tr_start..tr_end {
                // Read `m_low[tr, 0..rt]` once per tile row.
                job.push(Step::List {
                    what: "hc_rm load m_low",
                    entries: read_run(m_low, tr * m_ct, rt, m_buf),
                });
                for s in 0..streams {
                    let (mm_roles, mop) = &mm_cache[&(cols, s)];
                    job.push(Step::List {
                        what: "hc_rm mm l1",
                        entries: Vec::new(),
                    });
                    job.push(Step::Kernel {
                        roles: mm_roles.clone(),
                        init: mm_init.clone(),
                        mop: Box::new(*mop),
                        loops: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                        half: None,
                    });
                    job.push(Step::List {
                        what: "hc_rm mm out",
                        entries: Vec::new(),
                    });

                    let add_prev = s > 0;
                    let is_last = s + 1 == streams;
                    let (sf_roles, sf_loops) = &sf_cache[&(cols, add_prev, is_last)];
                    let gather_xn = read_run(xn, tr * xn_ct + s * ht + j0, cols, xn_buf);
                    let scatter = if is_last {
                        write_tiles(&out, tr, j0, cols, acc_buf)
                    } else {
                        Vec::new()
                    };
                    job.push(Step::List {
                        what: "hc_rm load xn",
                        entries: gather_xn,
                    });
                    job.push(Step::Kernel {
                        roles: sf_roles.clone(),
                        init: sf_init.clone(),
                        mop: Box::new([None; 3]),
                        loops: sf_loops.clone(),
                        half: None,
                    });
                    job.push(Step::List {
                        what: "hc_rm write mixed",
                        entries: scatter,
                    });
                }
            }
        }
    }

    let desc = OpDesc::new("hyper_read_mix", [m_low, w_up, xn], [&out]);
    Ok(ReadMixWork {
        out,
        jobs: per_unit,
        desc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;
    use crate::sfpu::ops::Broadcast;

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

    fn vals(seed: u64) -> [f32; 1024] {
        let special = [
            0.0f32, -0.0, 1.0, -1.0, 0.5, -2.5, 4.0, -3.5, 1e-30, -1e-20, 0.125, 3.25,
        ];
        let mut s = seed | 1;
        std::array::from_fn(|i| {
            if i < special.len() {
                return special[i];
            }
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
    }

    #[test]
    fn write_sum_sq_and_norm_scale_match_unfused_bits() {
        let x0 = to_tile(&vals(1));
        let x1 = to_tile(&vals(2));
        let y0 = to_tile(&vals(3));
        let y1 = to_tile(&vals(4));
        let w_raw = to_tile(&vals(5));
        let scale_row = to_tile(&vals(6));
        let eps = 1e-6f32;

        // Fused Phase 0 across 2 tiles on stream s=2.
        let mut vf = Vector::new();
        let mut bp = Program::with_policy(LoopPolicy::Unrolled);
        bp.broadcast_col(C_ROW, 2);
        vf.put_tile(C_ROW as usize, &w_raw);
        vf.run(&bp.finish()).unwrap();
        vf.put_tile(A_ROW as usize, &x0);
        vf.put_tile(B_ROW as usize, &y0);
        vf.run(&write_sum_sq_math(true, false).expand()).unwrap();
        let f_xn0 = vf.tile(OUT_ROW as usize);
        vf.put_tile(A_ROW as usize, &x1);
        vf.put_tile(B_ROW as usize, &y1);
        vf.run(&write_sum_sq_math(false, false).expand()).unwrap();
        let f_xn1 = vf.tile(OUT_ROW as usize);
        vf.run(&finish_rms_math(64, eps, 32).expand()).unwrap();
        let f_rms = vf.tile(OUT_ROW as usize);

        // Unfused oracle: MUL + ADD + norm::math.
        let (_, mul_code) =
            sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::None).unwrap();
        let (_, add_code) =
            sfpu::ops::code_for(crate::kind::ADD, [0.0; 2], Broadcast::None).unwrap();
        let mul_ins = mul_code.expand();
        let add_ins = add_code.expand();
        let mut wb = Vector::new();
        wb.put_tile(0, &w_raw);
        let mut bpw = Program::with_policy(LoopPolicy::Unrolled);
        bpw.broadcast_col(0, 2);
        wb.run(&bpw.finish()).unwrap();
        let w_bcast = wb.tile(0);

        let run_write = |x: &[u32], y: &[u32]| {
            let mut v = Vector::new();
            v.put_tile(A_ROW as usize, y);
            v.put_tile(B_ROW as usize, &w_bcast);
            v.run(&mul_ins).unwrap();
            let prod = v.tile(OUT_ROW as usize);
            v.put_tile(A_ROW as usize, x);
            v.put_tile(B_ROW as usize, &prod);
            v.run(&add_ins).unwrap();
            v.tile(OUT_ROW as usize)
        };
        let o_xn0 = run_write(&x0, &y0);
        let o_xn1 = run_write(&x1, &y1);
        assert_eq!(f_xn0, o_xn0, "x_next tile 0 mismatch");
        assert_eq!(f_xn1, o_xn1, "x_next tile 1 mismatch");

        let (sq, fin) = norm::math_of(2, 32, Statistic::Rms { eps }, 32);
        let mut vr = Vector::new();
        vr.put_tile(A_ROW as usize, &o_xn0);
        vr.run(&sq[0]).unwrap();
        vr.put_tile(A_ROW as usize, &o_xn1);
        vr.run(&sq[1]).unwrap();
        vr.run(&fin).unwrap();
        let o_rms = vr.tile(OUT_ROW as usize);
        assert_eq!(f_rms, o_rms, "rms stat mismatch");

        // Fused Phase 1 vs DIV(Col) + MUL(Row).
        let mut vp = Vector::new();
        vp.put_tile(A_ROW as usize, &f_xn0);
        vp.put_tile(C_ROW as usize, &f_rms);
        for r in 0..4 {
            vp.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| scale_row[c]);
            vp.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| scale_row[256 + c]);
        }
        let mut bp0 = Program::with_policy(LoopPolicy::Unrolled);
        bp0.broadcast_col0(C_ROW);
        vp.run(&bp0.finish()).unwrap();
        vp.run(&norm_scale_math(false).expand()).unwrap();
        let f_out = vp.tile(OUT_ROW as usize);

        let (_, div_code) = sfpu::ops::code_for(kind_sfpu::DIV, [0.0; 2], Broadcast::Col).unwrap();
        let (_, mulr_code) =
            sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::Row).unwrap();
        let mut vo = Vector::new();
        vo.put_tile(A_ROW as usize, &o_xn0);
        vo.put_tile(B_ROW as usize, &o_rms);
        vo.run(&div_code.expand()).unwrap();
        let quot = vo.tile(OUT_ROW as usize);
        vo.put_tile(A_ROW as usize, &quot);
        for r in 0..4 {
            vo.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| scale_row[c]);
            vo.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| scale_row[256 + c]);
        }
        vo.run(&mulr_code.expand()).unwrap();
        assert_eq!(
            f_out,
            vo.tile(OUT_ROW as usize),
            "Phase 1 norm*scale mismatch"
        );
    }

    #[test]
    fn mix_accum_matches_unfused_bits() {
        let a = to_tile(&vals(11));
        let b = to_tile(&vals(12));
        let prev = to_tile(&vals(13));
        let inv = 0.25f32;

        let mut vf = Vector::new();
        vf.put_tile(A_ROW as usize, &a);
        vf.put_tile(B_ROW as usize, &b);
        vf.put_tile(C_ROW as usize, &prev);
        vf.run(&mix_accum_math(true, Some(inv), false, false).expand())
            .unwrap();
        let got = vf.tile(OUT_ROW as usize);

        let (_, sig) = sfpu::ops::code_for(kind_sfpu::SIGMOID, [0.0; 2], Broadcast::None).unwrap();
        let (_, mul) = sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::None).unwrap();
        let (_, add) = sfpu::ops::code_for(crate::kind::ADD, [0.0; 2], Broadcast::None).unwrap();
        let (_, ms) =
            sfpu::ops::code_for(crate::kind::MUL_SCALAR, [inv, 0.0], Broadcast::None).unwrap();
        let mut vo = Vector::new();
        vo.put_tile(A_ROW as usize, &a);
        vo.run(&sig.expand()).unwrap();
        let sa = vo.tile(OUT_ROW as usize);
        vo.put_tile(A_ROW as usize, &sa);
        vo.put_tile(B_ROW as usize, &b);
        vo.run(&mul.expand()).unwrap();
        let prod = vo.tile(OUT_ROW as usize);
        vo.put_tile(A_ROW as usize, &prev);
        vo.put_tile(B_ROW as usize, &prod);
        vo.run(&add.expand()).unwrap();
        let sum = vo.tile(OUT_ROW as usize);
        vo.put_tile(A_ROW as usize, &sum);
        vo.run(&ms.expand()).unwrap();
        assert_eq!(got, vo.tile(OUT_ROW as usize), "mix_accum mismatch");
    }
}
