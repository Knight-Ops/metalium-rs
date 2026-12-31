//! Bit-preserving rectangular F32 copies using unpacker XY counters.
//! Column boundaries are whole 16-datum faces; rows may start anywhere.
use crate::{
    code::Programs,
    datapath, emit,
    memo::KeptPrograms,
    sfpu::kernel::{self, LayoutKey},
    tensor::{
        DramAlloc, DramTensor, Elem, OpPadding, Pad, PadNeed, Result, Step, TensorError, Work,
    },
};
use std::collections::BTreeMap;
use tt_isa::dm::words;
use tt_isa::{
    adc::{self, Coordinates, Targets, Xy},
    backend::{self, Before, ConfigWords},
    cfg::generated::{alu, thcon, unpack1},
    dm::{record, TILE_DATA, TILE_SLOT},
    isa::{Bits, Instruction},
    sync::{self, Unit},
};

/// The copy reads logical datums only and initializes all destination padding.
pub struct RectPadding;
impl OpPadding for RectPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Zero
    }
}

/// Rows of a face of the source, and where they go. `tile` is the source's tile, and to the kernel
/// the slot it was read to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Run {
    tile: usize,
    face: usize,
    src_row: usize,
    dst_row: usize,
    rows: usize,
}

fn geometry(source: &DramTensor, origin: [usize; 2], dims: [usize; 2]) -> Result<()> {
    source.expect("ADC rectangle copy", Elem::F32)?;
    if dims.contains(&0)
        || origin[1] % 16 != 0
        || dims[1] % 16 != 0
        || origin[0]
            .checked_add(dims[0])
            .is_none_or(|n| n > source.rows)
        || origin[1]
            .checked_add(dims[1])
            .is_none_or(|n| n > source.cols)
        || dims[0].checked_mul(dims[1]).is_none()
    {
        return Err(TensorError::Shape(
            "ADC copy requires an in-bounds nonempty rectangle with 16-column boundaries".into(),
        ));
    }
    Ok(())
}

fn runs(source: &DramTensor, origin: [usize; 2], dims: [usize; 2], tile: usize) -> Vec<Run> {
    let ct = dims[1].div_ceil(32);
    let (out_r, out_c) = (tile / ct * 32, tile % ct * 32);
    let src_ct = source.grid()[1];
    let mut result = Vec::new();
    for face in 0..4 {
        let (r0, c0) = (out_r + face / 2 * 16, out_c + face % 2 * 16);
        if r0 >= dims[0] || c0 >= dims[1] {
            continue;
        }
        let mut row = 0;
        let height = 16.min(dims[0] - r0);
        while row < height {
            let (sr, sc) = (origin[0] + r0 + row, origin[1] + c0);
            let rows = (16 - sr % 16).min(height - row);
            result.push(Run {
                tile: sr / 32 * src_ct + sc / 32,
                face: sr % 32 / 16 * 2 + sc % 32 / 16,
                src_row: sr % 16,
                dst_row: face * 16 + row,
                rows,
            });
            row += rows;
        }
    }
    result
}

fn cursor_rows(program: &mut Vec<Instruction>, mut input: usize, mut output: usize) {
    let step = |left: usize| Bits::<3>::low(left.min(7) as u32);
    while input != 0 || output != 0 {
        let (a, b) = (step(input), step(output));
        program.push(adc::advance_cursor(
            Targets::UNPACKER0,
            Coordinates::ROWS,
            Xy {
                y0: a,
                y1: b,
                ..Xy::default()
            },
        ));
        input -= a.get() as usize;
        output -= b.get() as usize;
    }
}

/// [`roles`] as a kernel's programs.
fn rectangle_programs(layout: &kernel::Layout, runs: Vec<Run>) -> Programs {
    static KEPT: KeptPrograms<(LayoutKey, Vec<Run>), Programs> =
        KeptPrograms::new("ADC rectangle programs");
    KEPT.get_or_build((layout.key(), runs), layout, |keep, (_, runs), layout| {
        keep.plain(roles(layout, runs))
    })
}

fn roles(layout: &kernel::Layout, runs: &[Run]) -> [Vec<Instruction>; 3] {
    let sems = layout.sems;
    // Clear before any unpack. Reversing the usual math/unpack handoff is
    // intentional: computed means cleared, unpacked means ready to pack.
    let mut math = vec![datapath::state_id()];
    math.extend(sync::take(sems.free, Before::MATRIX));
    let mut words = ConfigWords::new();
    emit::built(words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1));
    math.extend(datapath::config_program(&words));
    math.push(datapath::CLEAR_DST_RWC);
    math.push(datapath::CLEAR_DST);
    math.extend(sync::post_after(Unit::Matrix, sems.computed));

    let mut unpack = datapath::thread_config();
    unpack.extend(sync::take(sems.computed, Before::UNPACKER));
    for run in runs {
        unpack.push(backend::wait_for_unpacker0(Before::CONFIG));
        let mut words = ConfigWords::new();
        let at = layout.a_at + run.tile as u64 * TILE_SLOT + run.face as u64 * 1024;
        datapath::unpack_config(&mut words, datapath::flat_descriptor(16).with_y_dim(16), at);
        // Input is sixteen contiguous datums per source face row. Output
        // channel Y selects one sixteen-datum Dst row (byte stride 64).
        emit::built(words.set_all(&[
            (unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 64),
            (
                thcon::THCON_SEC0_REG5_Dest_cntx0_address,
                datapath::DST_BASE,
            ),
        ]));
        unpack.extend(datapath::config_program(&words));
        unpack.extend(datapath::clear_unpacker0_adcs());
        unpack.push(datapath::set_adc_x_unpack(0, 15));
        cursor_rows(&mut unpack, run.src_row, run.dst_row);
        let mut remaining = run.rows;
        while remaining != 0 {
            let count = remaining.min(7);
            for r in 0..count {
                unpack.push(datapath::unpack_instruction());
                // Counter mutation must follow retirement, not merely issue.
                unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
                if r + 1 < count {
                    unpack.push(adc::increment(
                        Targets::UNPACKER0,
                        Xy {
                            y0: Bits::ONE,
                            y1: Bits::ONE,
                            ..Xy::default()
                        },
                    ));
                }
            }
            remaining -= count;
            if remaining != 0 {
                // The live counters are anchor + count - 1. Restore them
                // from anchor + count, rather than adding count to live.
                cursor_rows(&mut unpack, count, count);
            }
        }
    }
    // Other Src programs reuse this thread's counters. Retire the final
    // unpack and restore the zero XY/ZW baseline before handing Dst off.
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    unpack.extend(datapath::clear_unpacker0_adcs());
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(sems.unpacked, Before::EVERYTHING));
    pack.extend(datapath::clear_adcs(Targets::PACKERS));
    pack.extend(datapath::pack_tile_from_dst(layout.out_at + TILE_DATA, 0));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    [unpack, math, pack]
}

pub(crate) fn build(
    alloc: &mut DramAlloc,
    source: &DramTensor,
    origin: [usize; 2],
    dims: [usize; 2],
) -> Result<Work> {
    geometry(source, origin, dims)?;
    // An output can touch up to two source tile columns and two tile rows.
    let layout = kernel::plan_layout(4, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let out = DramTensor::alloc_elem(alloc, dims[0], dims[1], Elem::F32)?;
    out.set_pad(RectPadding.produces(&[source]));
    let jobs = (0..out.grid()[0] * out.grid()[1])
        .map(|tile| {
            let mut runs = runs(source, origin, dims, tile);
            let mut sources = BTreeMap::new();
            for run in &runs {
                let index = sources.len();
                sources.entry(run.tile).or_insert(index);
            }
            for run in &mut runs {
                run.tile = sources[&run.tile];
            }
            let mut read = Vec::new();
            for (&src, &index) in &sources {
                read.push(
                    record::ReadRun {
                        first: src as u32,
                        count: 1,
                        at: (layout.a_at + index as u64 * TILE_SLOT) as u32,
                        flags: record::ReadRunFlags::empty(),
                        ct: 0,
                        rt: 0,
                    }
                    .encode(),
                );
                read.extend(source.tensor_ref().encode());
            }
            let mut write = vec![record::WriteRun {
                first: tile as u32,
                count: 1,
                at: layout.out_at as u32,
                ct: 0,
            }
            .encode()];
            write.extend(out.tensor_ref().encode());
            vec![
                Step::List {
                    what: "ADC rectangle gather",
                    entries: read,
                },
                Step::kernel(rectangle_programs(&layout, runs), layout.init.clone(), None),
                Step::List {
                    what: "ADC rectangle scatter",
                    entries: write,
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("adc rectangle", [source], [&out]);
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rectangle_runs_cover_each_output_datum_and_audit_the_pipeline() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let source = DramTensor::alloc_elem(&mut alloc, 97, 99, Elem::F32).unwrap();
        let work = build(&mut alloc, &source, [15, 16], [65, 80]).unwrap();
        for (tile, job) in work.jobs.iter().enumerate() {
            let runs = runs(&source, [15, 16], [65, 80], tile);
            assert_eq!(
                runs.iter().map(|r| r.rows * 16).sum::<usize>(),
                (65 - tile / 3 * 32).min(32) * (80 - tile % 3 * 32).min(32)
            );
            let Step::List { entries, .. } = &job[0] else {
                panic!("gather")
            };
            assert!(entries.chunks_exact(3).all(|r| r[0][0] == record::READ_RUN));
            let Step::Kernel { programs, .. } = &job[1] else {
                panic!("kernel")
            };
            let roles = programs.roles();
            let names: Vec<_> = roles[0].iter().map(|i| i.def().mnemonic()).collect();
            if runs.iter().any(|r| r.rows > 1) {
                assert!(names.contains(&"INCADCXY"));
            }
            assert!(names.contains(&"ADDRCRXY"));
            assert!(!roles
                .iter()
                .flatten()
                .any(|i| i.def().mnemonic().starts_with("SFP")));
        }
    }
}

/// A logical row fragment, independently mapped across plane/tile boundaries.
#[derive(Clone, Copy, Debug)]
struct Fragment {
    tile: usize,
    word: usize,
    count: usize,
    slab: usize,
}

fn plane_geometry(
    source: &DramTensor,
    shape: [usize; 4],
    origin: [usize; 2],
    dims: [usize; 2],
) -> Result<[usize; 2]> {
    source.expect("ADC plane copy", Elem::F32)?;
    let [w, z, y, x] = shape;
    let rows = w.checked_mul(z).and_then(|n| n.checked_mul(y));
    let refused = || {
        TensorError::Shape(
            "ADC plane copy requires matching nonempty F32 storage and an in-bounds W/Z rectangle"
                .into(),
        )
    };
    let out_rows = dims[0]
        .checked_mul(dims[1])
        .and_then(|n| n.checked_mul(y))
        .filter(|n| n.checked_mul(x).is_some())
        .ok_or_else(refused)?;
    if shape.contains(&0)
        || dims.contains(&0)
        || rows != Some(source.rows)
        || x != source.cols
        || origin[0].checked_add(dims[0]).is_none_or(|n| n > w)
        || origin[1].checked_add(dims[1]).is_none_or(|n| n > z)
    {
        return Err(refused());
    }
    Ok([out_rows, x])
}

fn fragments(
    source: &DramTensor,
    shape: [usize; 4],
    origin: [usize; 2],
    dims: [usize; 2],
    tile: usize,
) -> Vec<Fragment> {
    let [_, z, y, x] = shape;
    let rows = dims[0] * dims[1] * y;
    let ct = x.div_ceil(32);
    let mut result = Vec::new();
    for slab in 0..64 {
        let face = slab / 16;
        let row = tile / ct * 32 + face / 2 * 16 + slab % 16;
        let col = tile % ct * 32 + face % 2 * 16;
        if row >= rows || col >= x {
            continue;
        }
        let plane = row / y;
        let sr = ((origin[0] + plane / dims[1]) * z + origin[1] + plane % dims[1]) * y + row % y;
        result.push(Fragment {
            tile: sr / 32 * source.grid()[1] + col / 32,
            word: (sr % 32 / 16 * 2 + col % 32 / 16) * 256 + sr % 16 * 16,
            count: (x - col).min(16),
            slab,
        });
    }
    result
}

fn plane_roles(layout: &kernel::Layout) -> [Vec<Instruction>; 3] {
    let mut roles = roles(layout, &[]);
    let mut unpack = datapath::thread_config();
    unpack.extend(sync::take(layout.sems.computed, Before::UNPACKER));
    unpack.push(backend::wait_for_unpacker0(Before::CONFIG));
    let mut words = ConfigWords::new();
    // Eight Z rows per W group. The descriptor supplies input byte strides;
    // output strides explicitly map the same microplanes to complete Dst rows.
    datapath::unpack_config(
        &mut words,
        datapath::flat_descriptor(16).with_z_dim(8),
        layout.a_at + TILE_SLOT,
    );
    emit::built(words.set_all(&[
        (unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Zstride, 64),
        (unpack1::UNP0_ADDR_CTRL_ZW_REG_1_Wstride, 512),
    ]));
    unpack.extend(datapath::config_program(&words));
    unpack.extend(datapath::clear_unpacker0_adcs());
    unpack.push(datapath::set_adc_x_unpack(0, 15));
    for w in 0..8 {
        for z in 0..8 {
            unpack.push(datapath::unpack_instruction());
            unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
            if z != 7 {
                unpack.push(adc::increment_zw(
                    Targets::UNPACKER0,
                    adc::Zw {
                        z0: Bits::ONE,
                        z1: Bits::ONE,
                        ..Default::default()
                    },
                ));
            }
        }
        if w != 7 {
            unpack.push(adc::advance_cursor_zw(
                Targets::UNPACKER0,
                adc::ZwCoordinates::ALL,
                adc::Zw {
                    w0: Bits::ONE,
                    w1: Bits::ONE,
                    ..Default::default()
                },
            ));
        }
    }
    unpack.extend(datapath::clear_unpacker0_adcs());
    unpack.extend(sync::post_after(Unit::Unpacker0, layout.sems.unpacked));
    roles[0] = unpack;
    roles
}

pub(crate) fn build_planes(
    alloc: &mut DramAlloc,
    source: &DramTensor,
    shape: [usize; 4],
    origin: [usize; 2],
    dims: [usize; 2],
) -> Result<Work> {
    use tt_isa::dm::LIST_MAX;
    let [rows, cols] = plane_geometry(source, shape, origin, dims)?;
    // All three scratch slots, output slots and semaphores have overlapping
    // declared lifetimes. Scratch is bounded independently of global planes.
    let layout = kernel::plan_layout(3, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let stage = layout.a_at + TILE_SLOT;
    let zero = stage + TILE_SLOT;
    let out = DramTensor::alloc_elem(alloc, rows, cols, Elem::F32)?;
    out.set_pad(RectPadding.produces(&[source]));
    static KEPT: KeptPrograms<LayoutKey, Programs> = KeptPrograms::new("ADC plane programs");
    let programs = KEPT.get_or_build(layout.key(), &layout, |keep, _, layout| {
        keep.plain(plane_roles(layout))
    });
    let mut jobs = Vec::new();
    for tile in 0..out.grid()[0] * out.grid()[1] {
        let fs = fragments(source, shape, origin, dims, tile);
        let mut groups: BTreeMap<usize, Vec<Fragment>> = BTreeMap::new();
        for f in fs {
            groups.entry(f.tile).or_default().push(f);
        }
        let mut read = vec![
            words::Fill {
                op: words::FillOp::Words,
                value: 0,
                valid: 1 | (1 << 8),
                dst: zero as u32,
            }
            .encode(),
            words::L1Copy {
                op: words::CopyOp::Words,
                src: (zero + TILE_DATA + 4) as u32,
                dst: (stage + TILE_DATA) as u32,
                count: 1024,
                src_stride: 0,
                dst_stride: 4,
                reps: 0,
                steps: words::RepSteps::NONE,
            }
            .encode(),
        ];
        for (src, fs) in groups {
            read.push(
                record::ReadRun {
                    first: src as u32,
                    count: 1,
                    at: layout.a_at as u32,
                    flags: record::ReadRunFlags::empty(),
                    ct: 0,
                    rt: 0,
                }
                .encode(),
            );
            read.extend(source.tensor_ref().encode());
            for f in fs {
                read.push(
                    words::L1Copy {
                        op: words::CopyOp::Words,
                        src: (layout.a_at + TILE_DATA + f.word as u64 * 4) as u32,
                        dst: (stage + TILE_DATA + f.slab as u64 * 64) as u32,
                        count: f.count as u32,
                        src_stride: 4,
                        dst_stride: 4,
                        reps: 0,
                        steps: words::RepSteps::NONE,
                    }
                    .encode(),
                );
            }
        }
        // At most 64 source reads (three records each), 64 fragments and two
        // zeroing records: well within the existing mover list limit.
        assert!(read.len() <= LIST_MAX as usize);
        let mut write = vec![record::WriteRun {
            first: tile as u32,
            count: 1,
            at: layout.out_at as u32,
            ct: 0,
        }
        .encode()];
        write.extend(out.tensor_ref().encode());
        jobs.push(vec![
            Step::List {
                what: "ADC plane gather",
                entries: read,
            },
            Step::kernel(programs.clone(), layout.init.clone(), None),
            Step::List {
                what: "ADC plane scatter",
                entries: write,
            },
        ]);
    }
    let desc = crate::graph::OpDesc::new("adc planes", [source], [&out]);
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
mod plane_tests {
    use super::*;
    #[test]
    fn plane_fragments_match_flat_selection_and_program_uses_both_instructions() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        for y in [1, 17, 33] {
            for x in [1, 17, 33] {
                let source = DramTensor::alloc_elem(&mut alloc, 27 * y, x, Elem::F32).unwrap();
                let shape = [3, 9, y, x];
                let origin = [1, 2];
                let dims = [2, 7];
                let work = build_planes(&mut alloc, &source, shape, origin, dims).unwrap();
                let mut covered = vec![false; 14 * y * x];
                for (tile, job) in work.jobs.iter().enumerate() {
                    for f in fragments(&source, shape, origin, dims, tile) {
                        let face = f.slab / 16;
                        let row = tile / x.div_ceil(32) * 32 + face / 2 * 16 + f.slab % 16;
                        let col = tile % x.div_ceil(32) * 32 + face % 2 * 16;
                        let physical_row = f.tile / source.grid()[1] * 32
                            + (f.word / 256 / 2) * 16
                            + f.word % 256 / 16;
                        let physical_col = f.tile % source.grid()[1] * 32 + (f.word / 256 % 2) * 16;
                        let selected_plane = row / y;
                        let expected_row =
                            ((1 + selected_plane / 7) * 9 + 2 + selected_plane % 7) * y + row % y;
                        assert_eq!((physical_row, physical_col), (expected_row, col));
                        for c in col..col + f.count {
                            assert!(!covered[row * x + c]);
                            covered[row * x + c] = true;
                        }
                    }
                    let Step::Kernel { programs, .. } = &job[1] else {
                        panic!("kernel")
                    };
                    let roles = programs.roles();
                    let names: Vec<_> = roles[0].iter().map(|i| i.def().mnemonic()).collect();
                    assert_eq!(names.iter().filter(|&&n| n == "INCADCZW").count(), 56);
                    assert_eq!(names.iter().filter(|&&n| n == "ADDRCRZW").count(), 7);
                    assert!(!roles
                        .iter()
                        .flatten()
                        .any(|i| i.def().mnemonic().starts_with("SFP")));
                }
                assert!(covered.into_iter().all(|v| v));
            }
        }
    }
}
