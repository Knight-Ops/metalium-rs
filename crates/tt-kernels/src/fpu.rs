//! Explicit reduced-precision FPU pooling. These entry points never replace
//! an F32 SFPU reduction implicitly. GMPOOL is not an IEEE max instruction.
use crate::{
    code::Programs,
    datapath::{self, Unpacker},
    emit,
    matmul::SrcRoute,
    memo::KeptPrograms,
    sfpu::kernel::{self, Layout, LayoutKey},
    tensor::{DramAlloc, DramTensor, Elem, Pad, Placement, Result, Step, TensorError, Work},
};
use tt_isa::{
    backend::{Before, ConfigWords},
    cfg::generated::alu,
    dm::{op, record},
    isa::{generated::encode, Instruction},
    matrix::Banks,
    sync::{self, Unit},
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PoolOp {
    Max,
    /// Diagnostic ArgMax bit: raw I32 output words. The measured packed
    /// path exposes no indices; this is not a Burn pooling-index operation.
    MaxIndexProbe,
    Sum,
    Mean,
}

/// Pool one aligned 16x16 SrcA block over rows, producing 16 FP32 datums.
/// F32 inputs explicitly undergo BF16 Src truncation. Max uses exponent-only
/// unit scaling; sum/mean use four fidelity phases of GAPOOL with explicit
/// weights. This initial path refuses other shapes instead of ignoring ragged
/// lanes or silently changing general F32 reduction semantics.
pub(crate) fn block(alloc: &mut DramAlloc, a: &DramTensor, op: PoolOp) -> Result<Work> {
    a.expect("BF16 FPU pooling", Elem::F32)?;
    build(alloc, &a.placement, a.rows, a.cols, false, op)
}

/// GAPOOL sum blocks with FP32 continuation and explicit mean divisors.
/// Geometry is metadata; no tensor datum is read by the host.
pub(crate) fn windows<T: tt_device::Transport>(
    s: &mut crate::session::Session<T>,
    input: &crate::bf16::Bf16Tensor,
    windows: &[Vec<[usize; 2]>],
    divisors: &[usize],
    dims: [usize; 2],
) -> Result<DramTensor> {
    use crate::sfpu::ops::kind_sfpu;
    if dims[0].checked_mul(dims[1]) != Some(windows.len())
        || windows.is_empty()
        || divisors.len() != windows.len()
        || divisors.iter().any(|&n| n == 0 || n > 1 << 24)
        || windows
            .iter()
            .any(|w| w.is_empty() || w.iter().any(|&[r, c]| r >= input.rows || c >= input.cols))
    {
        return Err(TensorError::Shape("invalid BF16 pool windows".into()));
    }
    let mut temps = Vec::new();
    // One physical BF16 block is reused by all replayable window descriptors.
    let staging = s.repack_bf16_padded(input, &[None; 256], [16, 16], 0)?;
    let result = (|| {
        let mut outputs = Vec::new();
        for (group_index, group) in windows.chunks(16).enumerate() {
            let mut acc: Option<DramTensor> = None;
            for first in (0..group.iter().map(Vec::len).max().unwrap_or(0)).step_by(16) {
                let sources: Vec<_> = (0..256)
                    .map(|i| {
                        group
                            .get(i % 16)
                            .and_then(|w| w.get(first + i / 16))
                            .copied()
                    })
                    .collect();
                s.repack_bf16_padded_into(input, &sources, &staging, 0)?;
                let partial = s.bf16_pool_block(&staging, PoolOp::Sum)?;
                temps.push(partial.clone());
                acc = Some(if let Some(prior) = acc {
                    let out = s.eltwise(
                        crate::tensor::Eltwise {
                            kind: crate::kind::ADD,
                            scalar: 0.0,
                            scalar2: 0.0,
                        },
                        &prior,
                        Some(&partial),
                    )?;
                    // Both are consumed. Trace holds and deferred frees retain
                    // their allocations until the scheduled reads finish.
                    for spent in temps.drain(temps.len() - 2..).rev() {
                        let _ = s.free(spent);
                    }
                    temps.push(out.clone());
                    out
                } else {
                    partial
                });
            }
            let counts: Vec<_> = (0..16)
                .map(|i| divisors.get(group_index * 16 + i).copied().unwrap_or(1) as f32)
                .collect();
            let counts: Vec<_> = counts.into_iter().map(f32::to_bits).collect();
            let counts = s.metadata(&counts, [1, 16], Elem::F32)?;
            temps.push(counts.clone());
            let out = s.eltwise(
                crate::tensor::Eltwise {
                    kind: kind_sfpu::DIV,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &acc.expect("no window is empty"),
                Some(&counts),
            )?;
            for spent in temps.drain(temps.len() - 2..).rev() {
                let _ = s.free(spent);
            }
            temps.push(out.clone());
            outputs.push(out);
        }
        let refs: Vec<_> = outputs.iter().collect();
        let rows: Vec<_> = (0..outputs.len()).map(|i| (i, 0)).collect();
        let joined = s.gather_rows(&refs, &rows, 16)?;
        temps.push(joined.clone());
        let sources: Vec<_> = (0..windows.len()).map(|i| [i / 16, i % 16]).collect();
        s.repack(&joined, &sources, dims)
    })();
    for t in temps {
        let _ = s.free(t);
    }
    let _ = s.free_bf16(staging);
    result
}

pub(crate) fn bf16_block(
    alloc: &mut DramAlloc,
    a: &crate::bf16::Bf16Tensor,
    op: PoolOp,
) -> Result<Work> {
    build(alloc, &a.placement, a.rows, a.cols, true, op)
}

/// The programs that pool one block with `op`, its datums BF16 (`bf16`) or F32.
fn pool_programs(op: PoolOp, bf16: bool, layout: &Layout) -> Programs {
    static KEPT: KeptPrograms<(PoolOp, bool, LayoutKey), Programs> =
        KeptPrograms::new("FPU pool programs");
    KEPT.get_or_build(
        (op, bf16, layout.key()),
        layout,
        |keep, &(op, bf16, _), layout| keep.plain(pool_roles(op, bf16, layout)),
    )
}

fn pool_roles(op: PoolOp, bf16: bool, layout: &Layout) -> [Vec<Instruction>; 3] {
    let b_at = layout.b_at.expect("pool weights");
    let sems = layout.sems;
    let mut up = datapath::src_thread_config();
    // Prior matmuls leave face/context counters at their last tile. A flat
    // pooling run must establish both unpackers' complete ADC state.
    up.push(emit::built(
        encode::Setadcxy::ZERO
            .u0(1)
            .u1(1)
            .x0(1)
            .x1(1)
            .y0(1)
            .y1(1)
            .encode(),
    ));
    up.push(emit::built(
        encode::Setadczw::ZERO
            .u0(1)
            .u1(1)
            .z0(1)
            .z1(1)
            .w0(1)
            .w1(1)
            .encode(),
    ));
    up.extend(sync::take(sems.free, Before::UNPACKER));
    let mut words = ConfigWords::new();
    datapath::unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        datapath::flat_descriptor(256).with_in_data_format_raw(if bf16 { 5 } else { 0 }),
        layout.a_at,
        5,
    );
    datapath::unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        datapath::flat_descriptor(64),
        b_at + 16,
        5,
    );
    emit::built(words.set_all(&[
        (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
        (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0),
    ]));
    up.extend(datapath::config_program(&words));
    up.push(datapath::set_adc_x(Unpacker::SrcA, 0, 255));
    up.push(datapath::set_adc_x(Unpacker::SrcB, 0, 63));
    let (i, banks) = emit::built(
        Banks::after_reset().unpack_a(encode::UnpacrRegular::ZERO.multi_context_mode(1)),
    );
    up.push(i);
    let (i, mut banks) =
        emit::built(banks.unpack_b(encode::UnpacrRegular::ZERO.multi_context_mode(1)));
    up.push(i);
    up.push(emit::wait_for_unpacker0(Before::EVERYTHING));
    up.extend(sync::post_after(Unit::Unpacker1, sems.unpacked));

    let mut math = crate::matmul::math_prelude();
    math.extend(sync::take(sems.unpacked, Before::MATRIX));
    match op {
        PoolOp::Max | PoolOp::MaxIndexProbe => {
            let (i, next) = emit::built(
                banks.gmpool(encode::Gmpool::ZERO.arg_max(u32::from(op == PoolOp::MaxIndexProbe))),
            );
            math.push(i);
            banks = next;
        }
        PoolOp::Sum | PoolOp::Mean => {
            for _ in 0..4 {
                let (i, next) = emit::built(banks.gapool(crate::matmul::MATH_AM_PHASE, 0));
                math.push(i);
                banks = next;
            }
        }
    }
    math.push(emit::wait_for_matrix(Before::EVERYTHING));
    let (i, banks) = emit::built(banks.release_a());
    math.push(i);
    let (i, _) = emit::built(banks.release_b());
    math.push(i);
    math.extend(sync::post_after(Unit::Matrix, sems.computed));
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(datapath::pack_tile_from_dst(
        layout.out_at + tt_isa::dm::TILE_DATA,
        0,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    [up, math, pack]
}

fn build(
    alloc: &mut DramAlloc,
    placement: &Placement,
    rows: usize,
    cols: usize,
    bf16: bool,
    op: PoolOp,
) -> Result<Work> {
    if [rows, cols] != [16, 16] {
        return Err(TensorError::Shape(
            "FPU block pooling requires [16,16]".into(),
        ));
    }
    let layout = kernel::plan_layout(1, kernel::Operands::Binary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let b_at = layout.b_at.expect("pool weights");
    let programs = pool_programs(op, bf16, &layout);
    let out = DramTensor::alloc_elem(
        alloc,
        1,
        16,
        if op == PoolOp::MaxIndexProbe {
            Elem::I32
        } else {
            Elem::F32
        },
    )?;
    out.set_pad(Pad::Undefined);
    let slot = placement.slot(0);
    let mut gather = vec![[
        op::READ,
        slot.channel().index() as u32,
        0,
        slot.offset() as u32,
        layout.a_at as u32,
        slot.len() as u32,
        0,
        0,
    ]];
    let weight: f32 = if op == PoolOp::Mean { 1.0 / 16.0 } else { 1.0 };
    // FILL preserves its valid 1x1 datum; the unpack starts four datums
    // later, in the filled region, with a 16-byte aligned base.
    gather.push([
        op::FILL,
        weight.to_bits(),
        1 | (1 << 8),
        b_at as u32,
        0,
        0,
        0,
        0,
    ]);
    let mut scatter = vec![[record::WRITE_RUN, 0, 1, layout.out_at as u32, 0, 0, 0, 0]];
    scatter.extend(out.tensor_ref().encode());
    Ok(Work {
        desc: crate::graph::OpDesc::placed("fpu pool", [placement], [&out.placement]),
        out,
        jobs: vec![vec![
            Step::List {
                what: "FPU pool gather",
                entries: gather,
            },
            Step::kernel(programs, layout.init, None),
            Step::List {
                what: "FPU pool scatter",
                entries: scatter,
            },
        ]],
    })
}

/// The programs that transpose one face, its datums as `route` brings them into `SrcB`.
fn transpose_programs(route: SrcRoute, layout: &Layout) -> Programs {
    static KEPT: KeptPrograms<(SrcRoute, LayoutKey), Programs> =
        KeptPrograms::new("Src transpose programs");
    KEPT.get_or_build(
        (route, layout.key()),
        layout,
        |keep, &(route, _), layout| keep.plain(transpose_roles(route, layout)),
    )
}

fn transpose_roles(route: SrcRoute, layout: &Layout) -> [Vec<Instruction>; 3] {
    let sems = layout.sems;
    let mut up = datapath::src_thread_config();
    up.push(emit::built(
        encode::Setadcxy::ZERO
            .u0(1)
            .u1(1)
            .x0(1)
            .x1(1)
            .y0(1)
            .y1(1)
            .encode(),
    ));
    up.push(emit::built(
        encode::Setadczw::ZERO
            .u0(1)
            .u1(1)
            .z0(1)
            .z1(1)
            .w0(1)
            .w1(1)
            .encode(),
    ));
    up.extend(sync::take(sems.free, Before::UNPACKER));
    let mut words = ConfigWords::new();
    datapath::unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        datapath::flat_descriptor(512),
        layout.a_at,
        route.formats().1,
    );
    emit::built(words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1));
    up.extend(datapath::config_program(&words));
    up.push(datapath::set_adc_x(Unpacker::SrcB, 0, 511));
    let (i, banks) = emit::built(
        Banks::after_reset().unpack_b(encode::UnpacrRegular::ZERO.multi_context_mode(1)),
    );
    up.push(i);
    up.extend(sync::post_after(Unit::Unpacker1, sems.unpacked));
    let mut math = crate::matmul::math_prelude();
    math.extend(sync::take(sems.unpacked, Before::MATRIX));
    let (i, mut banks) = emit::built(banks.transpose_b());
    math.push(i);
    for row in 0..16 {
        let (i, next) =
            emit::built(banks.movb2d(encode::Movb2D::ZERO.src_row(16 + row).dst_row(row)));
        math.push(i);
        banks = next;
    }
    math.push(emit::wait_for_matrix(Before::EVERYTHING));
    let (i, _) = emit::built(banks.release_b());
    math.push(i);
    math.extend(sync::post_after(Unit::Matrix, sems.computed));
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(datapath::pack_tile_from_dst(
        layout.out_at + tt_isa::dm::TILE_DATA,
        0,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    [up, math, pack]
}

/// Explicit Src conversion followed by TRNSPSRCB on one face. Raw tensor
/// materialization must continue using the byte-preserving copy route.
pub(crate) fn transpose_block(
    alloc: &mut DramAlloc,
    input: &DramTensor,
    route: SrcRoute,
) -> Result<Work> {
    input.expect("Src transpose", Elem::F32)?;
    if [input.rows, input.cols] != [16, 16] || route == SrcRoute::Bf16FromBf16 {
        return Err(TensorError::Shape(
            "Src transpose requires a 16x16 F32 storage block and an F32 input route".into(),
        ));
    }
    let layout = kernel::plan_layout(1, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let programs = transpose_programs(route, &layout);
    let out = DramTensor::alloc(alloc, 16, 16)?;
    out.set_pad(Pad::Undefined);
    let slot = input.placement.slot(0);
    let mut gather = vec![[
        op::READ,
        slot.channel().index() as u32,
        0,
        slot.offset() as u32,
        layout.a_at as u32,
        slot.len() as u32,
        0,
        0,
    ]];
    // TRNSPSRCB transposes only SrcB rows 16..32. Duplicate the first
    // physical face into that half of the flat unpack stream; rows 0..16
    // are a control copy and must never supply the transposed output.
    gather.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
    gather.push([
        op::COPY_WORDS,
        (layout.a_at + tt_isa::dm::TILE_DATA) as u32,
        (layout.a_at + tt_isa::dm::TILE_DATA + 256 * 4) as u32,
        256,
        4,
        4,
        0,
        0,
    ]);
    let mut scatter = vec![[record::WRITE_RUN, 0, 1, layout.out_at as u32, 0, 0, 0, 0]];
    scatter.extend(out.tensor_ref().encode());
    Ok(Work {
        desc: crate::graph::OpDesc::new("src transpose", [input], [&out]),
        out,
        jobs: vec![vec![
            Step::List {
                what: "Src transpose gather",
                entries: gather,
            },
            Step::kernel(programs, layout.init, None),
            Step::List {
                what: "Src transpose scatter",
                entries: scatter,
            },
        ]],
    })
}
