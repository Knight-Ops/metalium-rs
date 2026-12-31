//! Explicit resident block-float storage. Conversion runs on Tensix; movers
//! only transfer bytes. Logical values are decoded F32, not a Burn dtype.
use crate::{
    code::Programs,
    datapath, emit,
    matmul::{late_math, LateMath},
    memo::KeptPrograms,
    sfpu::kernel::{self, LayoutKey},
    tensor::{DramAlloc, DramTensor, Elem, Job, Pad, Placement, Result, Step, TensorError, Work},
};
use tt_isa::dm::words;
use tt_isa::l1::{SLOT_BYTES, SLOT_DATA};
use tt_isa::{
    backend::{self, Before, ConfigWords},
    cfg::generated::{alu, thcon},
    dram::DramRange,
    format::TileFormat,
    isa::{generated::typed, Bits, Instruction},
    matrix::Banks,
    sync::{self, Unit},
    tile::{L1Format, TileImage},
};

/// Physical storage precision, ordered from lower to higher precision.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum BfpFormat {
    Bfp2,
    Bfp4,
    Bfp8,
}

impl BfpFormat {
    pub const fn l1_format(self) -> L1Format {
        match self {
            Self::Bfp8 => L1Format::Bfp8,
            Self::Bfp4 => L1Format::Bfp4,
            Self::Bfp2 => L1Format::Bfp2,
        }
    }
    pub fn tile_image(self) -> TileImage {
        TileImage::new(datapath::tile_descriptor(), self.l1_format())
            .expect("fixed BFP tile layout")
    }
    /// The exponent section and the packed datums, no header ([`TileFormat::slot_bytes`]).
    pub const fn slot_bytes(self) -> u64 {
        TileFormat::new(self.l1_format()).slot_bytes()
    }
    fn code(self) -> u32 {
        self.l1_format().code().expect("measured BFP format")
    }
    /// The same format as the host packer names it (`tt_layout::bfp`).
    pub const fn host(self) -> tt_layout::bfp::BfpFormat {
        match self {
            Self::Bfp8 => tt_layout::bfp::BfpFormat::Bfp8,
            Self::Bfp4 => tt_layout::bfp::BfpFormat::Bfp4,
            Self::Bfp2 => tt_layout::bfp::BfpFormat::Bfp2,
        }
    }
    /// The BFP format a tile of `format` is stored in, or `None` for a format that is not BFP.
    pub const fn of(format: TileFormat) -> Option<BfpFormat> {
        match format.l1() {
            L1Format::Bfp8 => Some(Self::Bfp8),
            L1Format::Bfp4 => Some(Self::Bfp4),
            L1Format::Bfp2 => Some(Self::Bfp2),
            _ => None,
        }
    }
}

/// A matrix of resident packed tiles, each four 16x16 faces. Every consecutive
/// 16 face-ordered datums shares an exponent. Padding is explicitly zero.
/// Fields are private so shape/format cannot be changed without conversion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BfpTensor {
    rows: usize,
    cols: usize,
    format: BfpFormat,
    pub(crate) placement: Placement,
}

impl BfpTensor {
    /// The tensor whose `rows x cols` tiles of `format` are `placement`'s slots: another handle
    /// on an allocation a [`DramTensor`] of [`Elem::Packed`] already names
    /// ([`DramTensor::as_bfp`]).
    pub(crate) fn from_parts(
        rows: usize,
        cols: usize,
        format: BfpFormat,
        placement: Placement,
    ) -> Self {
        BfpTensor {
            rows,
            cols,
            format,
            placement,
        }
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn format(&self) -> BfpFormat {
        self.format
    }
    pub fn pad(&self) -> Pad {
        Pad::Zero
    }
    pub fn tile_count(&self) -> usize {
        self.placement.tiles()
    }
    pub fn slot(&self, tile: usize) -> DramRange {
        self.placement.slot(tile)
    }
    /// Its placement (a view's borrows its parent's tiles).
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    /// Shares whole tile rows and their original exponent groups. Freeing the
    /// view does not free its parent; the parent must remain live while used.
    pub fn rows_view(&self, first: usize, rows: usize) -> Result<Self> {
        let end = first
            .checked_add(rows)
            .ok_or_else(|| TensorError::Shape("BFP row view overflow".into()))?;
        if rows == 0 || first % 32 != 0 || end > self.rows || (end % 32 != 0 && end != self.rows) {
            return Err(TensorError::Shape(
                "BFP row view requires whole tile rows".into(),
            ));
        }
        let ct = self.cols.div_ceil(32);
        Ok(Self {
            rows,
            cols: self.cols,
            format: self.format,
            placement: self
                .placement
                .borrowed_tiles(first / 32 * ct, rows.div_ceil(32) * ct),
        })
    }
    /// Shares `tiles` consecutive tiles of the placement from tile `first` on: unlike a
    /// row view, not a matrix shape — one run of a column block of an interleaved tensor
    /// is one such view per tile row. The `rows`/`cols` stay the parent's; only the
    /// placement names what a transfer touches.
    pub fn tiles_view(&self, first: usize, tiles: usize) -> Result<Self> {
        let end = first
            .checked_add(tiles)
            .ok_or_else(|| TensorError::Shape("BFP tile view overflow".into()))?;
        if tiles == 0 || end > self.tile_count() {
            return Err(TensorError::Shape("BFP tile view out of range".into()));
        }
        Ok(Self {
            placement: self.placement.borrowed_tiles(first, tiles),
            ..self.clone()
        })
    }
}

fn transfer(range: DramRange, read: bool, offset: u32, l1: u32, bytes: u32) -> [u32; 8] {
    words::Move {
        op: if read {
            words::MoveOp::Read
        } else {
            words::MoveOp::Write
        },
        channel: u32::from(range.channel().index()),
        port: 0,
        offset: range.offset32() + offset,
        l1,
        len: bytes,
    }
    .encode()
}

fn roles(
    layout: &kernel::Layout,
    format: BfpFormat,
    compress: bool,
    late: LateMath,
) -> [Vec<Instruction>; 3] {
    let s = layout.sems;
    let mut unpack = if compress {
        datapath::thread_config()
    } else {
        datapath::src_thread_config()
    };
    unpack.extend(datapath::clear_unpacker0_adcs());
    unpack.extend(sync::take(s.free, Before::UNPACKER));
    let mut words = ConfigWords::new();
    let mut math = crate::matmul::conversion_math(compress, late);
    math.extend(sync::take(s.unpacked, Before::MATRIX));
    if compress {
        datapath::tile_unpack_config(&mut words, layout.a_at);
        unpack.extend(datapath::config_program(&words));
        unpack.extend(datapath::unpack_tile_to_dst(layout.a_at, 0));
    } else {
        datapath::unpack_src_config(
            &mut words,
            datapath::Unpacker::SrcA,
            datapath::flat_descriptor(128).with_in_data_format_raw(format.code()),
            layout.a_at,
            format.code(),
        );
        emit::built(words.set_all(&[
            (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
            (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1),
        ]));
        unpack.extend(datapath::config_program(&words));
        unpack.push(datapath::set_adc_x(datapath::Unpacker::SrcA, 0, 127));
        let (i, banks) = Banks::after_reset().unpack_a(datapath::UNPACK);
        unpack.push(i);
        let (i, banks) = banks.mova2d(typed::Mova2D {
            move8_rows: Bits::ONE,
            ..typed::Mova2D::ZERO
        });
        math.push(i);
        math.push(backend::wait_for_matrix(Before::EVERYTHING));
        let (i, _) = banks.release_a();
        math.push(i);
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    math.extend(sync::post_after(Unit::Matrix, s.computed));
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.push(backend::wait_for_packer(Before::CONFIG));
    let mut words = ConfigWords::new();
    // Expanded, FP32; compressed, `format`'s.
    let out = if compress {
        TileFormat::new(format.l1_format())
    } else {
        TileFormat::FP32
    };
    datapath::pack_config(&mut words, layout.out_at + out.l1_data());
    emit::built(words.set(alu::ALU_ROUNDING_MODE_Packer_srnd_en, 0));
    if compress {
        emit::built(words.set_all(&[
            (thcon::THCON_SEC0_REG1_Out_data_format, format.code()),
            (
                thcon::THCON_SEC0_REG1_Exp_section_size,
                (format.tile_image().exponent_section_bytes() / 16) as u32,
            ),
        ]));
    }
    pack.extend(datapath::config_program(&words));
    pack.extend(datapath::pack_rows(if compress { 64 } else { 8 }));
    pack.extend(sync::post_after(Unit::Packer, s.free));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    [unpack, math, pack]
}

/// [`roles`] as a kernel's programs.
fn programs(layout: &kernel::Layout, format: BfpFormat, compress: bool) -> Programs {
    static KEPT: KeptPrograms<(LayoutKey, BfpFormat, bool, LateMath), Programs> =
        KeptPrograms::new("BFP conversion programs");
    let key = (layout.key(), format, compress, late_math());
    KEPT.get_or_build(key, layout, |keep, k, layout| {
        let &(_, format, compress, late) = k;
        keep.plain(roles(layout, format, compress, late))
    })
}

pub(crate) fn compress(
    alloc: &mut DramAlloc,
    input: &DramTensor,
    format: BfpFormat,
    laid: crate::tensor::Layout,
) -> Result<(BfpTensor, Vec<Job>)> {
    input.expect("BFP conversion", Elem::F32)?;
    if input.pad() != Pad::Zero {
        return Err(TensorError::Shape(
            "BFP conversion requires zero padding".into(),
        ));
    }
    let layout = kernel::plan_layout(1, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let programs = programs(&layout, format, true);
    let stored = TileFormat::new(format.l1_format());
    let out = BfpTensor {
        rows: input.rows,
        cols: input.cols,
        format,
        placement: alloc.alloc_laid(input.grid(), format.slot_bytes(), laid)?,
    };
    let jobs = (0..input.placement.tiles())
        .map(|t| {
            vec![
                Step::List {
                    what: "BFP pack gather",
                    entries: vec![transfer(input.slot(t), true, 0, layout.a_at, SLOT_BYTES)],
                },
                Step::kernel(programs.clone(), layout.init.clone(), None),
                Step::List {
                    what: "BFP pack scatter",
                    entries: vec![transfer(
                        out.slot(t),
                        false,
                        stored.l1_data(),
                        layout.out_at + stored.l1_data(),
                        stored.data_bytes() as u32,
                    )],
                },
            ]
        })
        .collect();
    Ok((out, jobs))
}

pub(crate) fn expand(alloc: &mut DramAlloc, input: &BfpTensor) -> Result<Work> {
    // The additional declared operand slot holds the exponent stream across
    // eight bounded Src bank conversions. No packed numerical work runs on B.
    let layout = kernel::plan_layout(1, kernel::Operands::Binary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let scratch = layout.b_at.expect("declared exponent and datum scratch");
    let values = TileFormat::new(input.format.l1_format()).l1_data();
    let exponents = scratch + values;
    let programs = programs(&layout, input.format, false);
    let out = DramTensor::alloc(alloc, input.rows, input.cols)?;
    let chunk_bytes = 128 * input.format.l1_format().datum_bits() / 8;
    let mut jobs = Vec::new();
    for t in 0..input.tile_count() {
        let mut job = vec![Step::List {
            what: "BFP exponent gather",
            entries: vec![transfer(input.slot(t), true, values, exponents, 64)],
        }];
        for chunk in 0..8u32 {
            let offset = values
                + input.format.tile_image().exponent_section_bytes() as u32
                + chunk * chunk_bytes;
            // NoC reads require congruent GDDR/L1 low six address bits.
            // Read into declared scratch, then byte-preserving halfword copy
            // to the compact unpack image. Exponents remain live at +16..80.
            let datums = scratch + 128 + offset % 64;
            job.push(Step::List {
                what: "BFP unpack gather",
                entries: vec![
                    transfer(input.slot(t), true, offset, datums, chunk_bytes),
                    words::L1Copy {
                        op: words::CopyOp::Halfwords,
                        src: datums,
                        dst: layout.a_at + 32,
                        count: chunk_bytes / 2,
                        src_stride: 2,
                        dst_stride: 2,
                        reps: 0,
                        steps: words::RepSteps::NONE,
                    }
                    .encode(),
                    words::L1Copy {
                        op: words::CopyOp::Halfwords,
                        src: exponents + chunk * 8,
                        dst: layout.a_at + 16,
                        count: 4,
                        src_stride: 2,
                        dst_stride: 2,
                        reps: 0,
                        steps: words::RepSteps::NONE,
                    }
                    .encode(),
                ],
            });
            job.push(Step::kernel(programs.clone(), layout.init.clone(), None));
            job.push(Step::List {
                what: "BFP unpack scatter",
                entries: vec![transfer(
                    out.slot(t),
                    false,
                    SLOT_DATA + chunk * 512,
                    layout.out_at + SLOT_DATA,
                    512,
                )],
            });
        }
        jobs.push(job);
    }
    out.set_pad(Pad::Zero);
    let desc = crate::graph::OpDesc::placed("bfp expand", [&input.placement], [&out.placement]);
    Ok(Work { out, jobs, desc })
}

pub(crate) fn copy_into(src: &BfpTensor, dst: &BfpTensor) -> Result<Vec<Job>> {
    if (src.rows, src.cols, src.format) != (dst.rows, dst.cols, dst.format) {
        return Err(TensorError::Shape(
            "BFP copy_into shapes or formats differ".into(),
        ));
    }
    let layout = kernel::plan_layout(1, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    Ok((0..src.tile_count())
        .map(|t| {
            vec![Step::Transfer {
                what: "BFP physical copy",
                depth: 1,
                batches: vec![crate::tensor::TransferBatch {
                    read: vec![transfer(
                        src.slot(t),
                        true,
                        0,
                        layout.a_at,
                        src.format.slot_bytes() as u32,
                    )],
                    write: vec![transfer(
                        dst.slot(t),
                        false,
                        0,
                        layout.a_at,
                        dst.format.slot_bytes() as u32,
                    )],
                }],
            }]
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unpacker writes `Dst` with nothing ordering it after the math role's start
    /// (`step94_bfp_storage`'s late math thread): that role must not clear it.
    #[test]
    fn a_math_role_whose_tile_is_unpacked_to_dst_does_not_clear_it() {
        let layout = crate::sfpu::kernel::plan_layout(1, crate::sfpu::kernel::Operands::Unary);
        let layout = layout.unwrap();
        let clear = datapath::CLEAR_DST;
        assert!(!roles(&layout, BfpFormat::Bfp8, true, Default::default())[1].contains(&clear));
        assert!(roles(&layout, BfpFormat::Bfp8, false, Default::default())[1].contains(&clear));
    }
}
