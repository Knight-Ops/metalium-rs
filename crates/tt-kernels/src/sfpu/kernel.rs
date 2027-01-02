//! The SFPU tile kernel (`isa-coverage.md` F3): a run of tiles through
//! `Dst`, an SFPU program over each.
//!
//! Three roles, as LLK splits them: T0 unpacks each tile's operands into
//! `Dst` -- `A` to rows 0..64, `B` to rows 64..128 -- T1 runs the op's program,
//! which writes its result to rows 128..192, and T2 packs those rows to the
//! tile's output slot. The data mover gathers the run's operands into L1
//! before the kernel and scatters the outputs after it
//! (`tt_isa::dm::record::{READ_RUN, WRITE_RUN}`), so the kernel sees only L1.
//!
//! The roles hand each tile on through three semaphores, declared through
//! `crate::l1` like every kernel's: `unpacked` (T0 -> T1), `computed` (T1 ->
//! T2) and `free` (T2 -> T0: the packer has read `Dst`, the next tile may be
//! unpacked over it). The consumer waits -- `STALLWAIT` blocks the
//! *consumer*'s unit (divergence row 46) -- and each producer posts only once
//! its unit has finished. A run takes every one it posts, so it leaves them as
//! it found them (`unpacked` and `computed` at zero, `free` at one) and the
//! mover can run kernels back to back (`Kernel::restores_semaphores`).
//!
//! One tile at a time: the three roles overlap across a tile's stages only in
//! that each starts its next tile's setup while waiting. Double-buffering
//! `Dst` is 9.8's.

use tt_isa::backend::{self, Before, ConfigWords, Gpr};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::generated::typed::Mova2D;
use tt_isa::isa::{Bits, Instruction};
use tt_isa::l1::SLOT_DATA;
use tt_isa::sync::{self, Semaphore, Unit};

use crate::code::{Code, Loop};
use crate::datapath::{
    config_program, pack_tile_from_dst, state_id, thread_config, tile_unpack_config,
    unpack_datums_to_dst, unpack_tile_to_dst, TILE_DATUMS, UNPACK,
};
use crate::emit;
use crate::job::slot;
use crate::l1::{PlanError, Requirements};
use crate::pack_run::PackRun;
use crate::runtime::SemaphoreInit;

/// Where an op's operands are in `Dst`, and its result.
pub const A_ROW: u32 = 0;
pub const B_ROW: u32 = 64;
pub const OUT_ROW: u32 = 128;
/// A ternary op's third operand (`Operands::Ternary`): inside 32-bit `Dst`'s
/// 512 rows (`Dst.md`).
pub const C_ROW: u32 = 192;
/// Rows a program may spill registers to (`log1p`, `pow`): no unpacker writes
/// them, no packer reads them.
pub const SPILL_ROW: u32 = 256;

/// What a tile's second operand is.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Operands {
    /// `A` only.
    Unary,
    /// `A` and `B`, the same shape.
    Binary,
    /// `A`, and `B`'s first row broadcast down every row: `B`'s row 0 is laid
    /// into `Dst` four times over, its first face's sixteen columns in rows
    /// `B_ROW..B_ROW + 4` and its second face's in `B_ROW + 4..B_ROW + 8`, so
    /// one `SFPLOAD` of either group gives every lane its column's value
    /// (`Program`s read them with [`bias_row`]).
    RowBroadcast,
    /// `A`, and `B`'s first column broadcast across every column: the mover
    /// reads `B`'s tile as it lies (`record::ReadRunFlags::COL_AS_IT_LIES`), the
    /// kernel unpacks it as [`Operands::Binary`] does, and the program copies
    /// column 0 into every column first ([`crate::sfpu::Program::broadcast_col0`]).
    ColBroadcast,
    /// `A`, `B` and `C`, the same shape: `C` to rows `C_ROW..C_ROW + 64`.
    Ternary,
}

/// How a run holds its operands and its result: FP32, or BF16 arithmetic without a widening op
/// first (`docs/adr/0006-two-numeric-contracts-reference-and-performance.md`). A BF16 run computes what widening each operand
/// (`bf16::expand`), the F32 op, and narrowing its result (`bf16::compress`) compute, bit for
/// bit: its prologue is the expand's own sequence -- each operand through `SrcA` in eight chunks
/// of 128 datums, a `MOVA2D` each into its `Dst` rows, FP32 there -- its program is the F32 op's,
/// and its result is rounded by the compress's own SFPU quantize (`bf16::quantize_code`) before
/// the pack. The caller appends that quantize to the op's program
/// (`sfpu::ops::code_for_rows_as`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Formats {
    pub input: Input,
    pub out: Out,
}

impl Formats {
    /// FP32 operands, an FP32 result: every run before native BF16.
    pub const FP32: Formats = Formats {
        input: Input::Fp32,
        out: Out::Fp32,
    };

    /// The format the packer writes.
    pub fn pack(&self) -> tt_isa::tile::L1Format {
        match self.out {
            Out::Bf16 | Out::Bf16TiesAway | Out::Bf16Unrounded => tt_isa::tile::L1Format::Bf16,
            Out::Bfp8 => tt_isa::tile::L1Format::Bfp8,
            Out::Fp32 | Out::Bf16AsFp32 => tt_isa::tile::L1Format::Fp32,
        }
    }
}

/// What a run's operands are, every one of them ([`Formats`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Input {
    /// FP32 tiles, unpacked to `Dst`.
    #[default]
    Fp32,
    /// A BF16 tile in its L1 slot: its header, then 1,024 two-byte datums (as `record::READ_RUN`
    /// reads a BF16 tensor's slot whole).
    Bf16,
    /// A BFP8 tile in its L1 slot, whole: 64 exponents, then 1,024 one-byte datums, no header.
    /// Its exponents lie apart from its datums, so it goes through `SrcA` in one piece, which holds
    /// a tile, and to `Dst` in eight moves.
    Bfp8,
}

impl Input {
    /// Whether the operands go through `SrcA`, widened on their way to `Dst`.
    pub fn packed(self) -> bool {
        self != Input::Fp32
    }

    /// The format a tile lies in L1 in.
    const fn tile(self) -> tt_isa::format::TileFormat {
        match self {
            Input::Fp32 => tt_isa::format::TileFormat::FP32,
            Input::Bf16 => tt_isa::format::TileFormat::BF16,
            Input::Bfp8 => tt_isa::format::TileFormat::BFP8,
        }
    }

    /// The pieces a packed tile is unpacked in, and the datums of each.
    fn pieces(self) -> (u32, u32) {
        match self {
            Input::Bfp8 => (1, TILE_DATUMS),
            _ => (CHUNKS, crate::datapath::BF16_CHUNK_DATUMS),
        }
    }
}

/// What a run's result is ([`Formats`]).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Out {
    /// FP32 datums, as computed.
    #[default]
    Fp32,
    /// Rounded to BF16 and packed as BF16: 2,048 bytes of data a tile.
    Bf16,
    /// Rounded to BF16 and packed as FP32, the BF16 bits in each datum's high half: the
    /// simulator gate's form of [`Out::Bf16`], whose pack ttsim refuses (`PACR` mode 0x105).
    Bf16AsFp32,
    /// Packed as BF16, rounded by the packer as it reads `Dst`: to nearest, a tie away from zero. No
    /// SFPU work, and other bits than [`Out::Bf16`] at a tie. A product's only: what the packer makes of a
    /// NaN (infinity), a subnormal and `-0` (zero) no result of the Matrix Unit is.
    Bf16TiesAway,
    /// Packed as BF16 without a rounding, which the packer then truncates: for a program that has rounded
    /// in its own way (`tile_op::cast`), and a gate's negative control (`tensor::probe_bf16_result`).
    Bf16Unrounded,
    /// Packed as BFP8 from the FP32 datums, as `bfp::compress` packs a weight: each group of sixteen
    /// shares an exponent (`tt_layout::bfp`, the packer bit for bit). A weight stream's result only
    /// (`matmul::weight_stream`).
    Bfp8,
}

impl Out {
    /// Whether the result is rounded to BF16 in `Dst`, before its pack.
    pub fn quantized(self) -> bool {
        matches!(self, Out::Bf16 | Out::Bf16AsFp32)
    }
}

/// The `Dst` row of the broadcast row's group for row group `g` of a tile:
/// faces 0 and 2 (row groups 0..4 and 8..12) take columns 0..16, faces 1 and 3
/// columns 16..32.
pub const fn bias_row(g: u32) -> u32 {
    if (g / 4) % 2 == 0 {
        B_ROW
    } else {
        B_ROW + 4
    }
}

/// The kernel's three semaphores, as a plan placed them.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SfpuSemaphores {
    pub unpacked: Semaphore,
    pub computed: Semaphore,
    pub free: Semaphore,
}

/// Where a run of `tiles` tiles lives in L1, and its semaphores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub tiles: usize,
    /// The first operand's slots, one per tile.
    pub a_at: u32,
    /// The second operand's, unless unary.
    pub b_at: Option<u32>,
    /// `B` is one slot, read for every tile: a `[rows, 1]` column that every tile of a row
    /// broadcasts ([`Operands::ColBroadcast`]), held in L1 once (`crate::attention`).
    pub b_once: bool,
    /// The tiles are runs of `per` tiles, one an item (`crate::attention`'s jobs of several
    /// heads), each with its own `B`: with [`Layout::b_once`], an item's one slot (tile `n`'s
    /// `B` is slot `n / per`, a column held once an item); otherwise one run of `per` slots that
    /// every item reads in turn (slot `n % per`, the mask row every head shares). `None`, or a
    /// `per` of the whole run, is the run's `B` as `b_once` alone says.
    pub b_per: Option<usize>,
    /// The third operand's, for a ternary op.
    pub c_at: Option<u32>,
    /// The packer's output slots: datums at `TILE_DATA` past each slot's start.
    pub out_at: u32,
    pub sems: SfpuSemaphores,
    pub init: Vec<SemaphoreInit>,
}

/// Where a [`Layout`] is, as a part of a key.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayoutKey {
    tiles: usize,
    slots: [Option<u32>; 4],
    b_once: bool,
    b_per: Option<usize>,
    sems: SfpuSemaphores,
}

impl Layout {
    /// What of it a run's programs name: all but how its semaphores start.
    pub(crate) fn key(&self) -> LayoutKey {
        let &Layout {
            tiles,
            a_at,
            b_at,
            b_once,
            b_per,
            c_at,
            out_at,
            sems,
            init: _,
        } = self;
        LayoutKey {
            tiles,
            slots: [Some(a_at), b_at, c_at, Some(out_at)],
            b_once,
            b_per,
            sems,
        }
    }

    /// This layout with every slot `by` bytes on, its semaphores where they
    /// were: the second half of a double-buffered pair.
    pub fn shifted(&self, by: u32) -> Layout {
        Layout {
            a_at: self.a_at + by,
            b_at: self.b_at.map(|b| b + by),
            c_at: self.c_at.map(|c| c + by),
            out_at: self.out_at + by,
            ..self.clone()
        }
    }
}

/// Plan a run of `tiles` tiles in the data arena: slots for the operands and
/// the outputs, and the three semaphores.
pub fn plan_layout(tiles: usize, operands: Operands) -> Result<Layout, PlanError> {
    plan_layout_in(tiles, operands, crate::l1::arena())
}

/// [`plan_layout`] in `arena`: half the data arena, for a run double-buffered
/// with the next (`crate::matmul::half_arena`, then [`Layout::shifted`]).
pub fn plan_layout_in(
    tiles: usize,
    operands: Operands,
    arena: tt_isa::l1::Region,
) -> Result<Layout, PlanError> {
    let req = std::sync::Arc::new(requirements(tiles, operands));
    let plan = req.plan(arena)?;
    Ok(Layout::placed(
        tiles,
        operands,
        &crate::l1::Placed::new(req, plan, 0),
    ))
}

/// What a run of `tiles` tiles needs: slots for the operands and the outputs, and the three
/// semaphores ([`Layout::placed`] reads them back).
pub fn requirements(tiles: usize, operands: Operands) -> Requirements {
    let mut req = Requirements::new(1);
    let bytes = tiles as u64 * TILE_SLOT;
    let align = tt_isa::dram::ALIGN;
    req.scratch("sfpu A slots", bytes, align, 0..1);
    if operands != Operands::Unary {
        req.scratch("sfpu B slots", bytes, align, 0..1);
    }
    if operands == Operands::Ternary {
        req.scratch("sfpu C slots", bytes, align, 0..1);
    }
    req.scratch("sfpu output slots", bytes, align, 0..1);
    // Declared in this order so the planner numbers them as a matmul's are --
    // the first starting at zero, the second at one -- and a tile that ran
    // one needs no setup run before the other (`runtime::Resident`).
    req.semaphore("sfpu unpacked", 0, 0..1);
    req.semaphore("sfpu Dst free", 1, 0..1);
    req.semaphore("sfpu computed", 0, 0..1);
    req
}

impl Layout {
    /// A run of `tiles` tiles where its [`requirements`] were placed.
    pub fn placed(tiles: usize, operands: Operands, l1: &crate::l1::Placed) -> Layout {
        Layout {
            tiles,
            a_at: l1.addr("sfpu A slots"),
            b_at: (operands != Operands::Unary).then(|| l1.addr("sfpu B slots")),
            b_once: false,
            b_per: None,
            c_at: (operands == Operands::Ternary).then(|| l1.addr("sfpu C slots")),
            out_at: l1.addr("sfpu output slots"),
            sems: SfpuSemaphores {
                unpacked: l1.semaphore("sfpu unpacked"),
                computed: l1.semaphore("sfpu computed"),
                free: l1.semaphore("sfpu Dst free"),
            },
            init: l1.semaphore_init(),
        }
    }
}

/// Most tiles a run may have: a slot per operand and one for the output, each,
/// in the data arena.
#[cfg(test)]
pub fn max_tiles(operands: Operands) -> usize {
    max_tiles_in(operands, crate::l1::arena().len())
}

/// Most tiles a run may have in an arena of `bytes`: a slot per operand and one for the output,
/// each.
pub fn max_tiles_in(operands: Operands, bytes: u64) -> usize {
    let per = match operands {
        Operands::Unary => 2,
        Operands::Ternary => 4,
        _ => 3,
    };
    (bytes / (per * TILE_SLOT)) as usize
}

/// The three role programs of a run over `layout`'s tiles, `math` -- one
/// tile's SFPU program, reading `A_ROW` (and `B_ROW`) and writing `OUT_ROW`
/// -- run once per tile.
pub fn roles(layout: &Layout, operands: Operands, math: &[Instruction]) -> [Vec<Instruction>; 3] {
    let (code, loops) = roles_code(layout, operands, &crate::code::Code::plain(math.to_vec()));
    std::array::from_fn(|t| {
        crate::code::Code {
            ins: code[t].clone(),
            loops: loops[t].clone(),
        }
        .expand()
    })
}

/// [`roles`] as the role slots hold them, with each role's block repeats
/// (`crate::code`): the math role's per-tile block -- the same for every tile
/// -- stored once and repeated once per tile, and `math`'s own row loops
/// inside it, so a run's math program is one tile's whatever its length.
pub fn roles_code(
    layout: &Layout,
    operands: Operands,
    math: &crate::code::Code,
) -> crate::code::LoopedRoles {
    roles_code_as(layout, operands, math, Formats::FP32)
}

/// [`roles_code`] with the operands and result held as `formats` says. A BF16 run's `math`
/// already ends in the quantize its result takes, where it takes one ([`Formats`]).
pub fn roles_code_as(
    layout: &Layout,
    operands: Operands,
    math: &crate::code::Code,
    formats: Formats,
) -> crate::code::LoopedRoles {
    roles_code_validated(layout, operands, math, false, formats)
}

pub(crate) fn roles_code_validated(
    layout: &Layout,
    operands: Operands,
    math: &crate::code::Code,
    checked: bool,
    formats: Formats,
) -> crate::code::LoopedRoles {
    assert!(
        !formats.input.packed() || widened_rows(operands).is_some(),
        "{operands:?} has no packed form"
    );
    assert!(
        !(checked && formats != Formats::FP32),
        "a checked run is FP32"
    );
    roles_looped(layout, operands, math, checked, formats)
        .unwrap_or_else(|| roles_unrolled(layout, operands, math, checked, formats))
}

/// The `Dst` rows a BF16 run widens its operands' tiles into, in the order it reads them; `None`
/// for a row broadcast, whose kernel lays `B`'s row out by face rows (no BF16 form yet).
pub fn widened_rows(operands: Operands) -> Option<&'static [u32]> {
    match operands {
        Operands::Unary => Some(&[A_ROW]),
        Operands::Binary | Operands::ColBroadcast => Some(&[A_ROW, B_ROW]),
        Operands::Ternary => Some(&[A_ROW, B_ROW, C_ROW]),
        Operands::RowBroadcast => None,
    }
}

/// One piece of a packed operand's widening, as `bf16::expand` moves it: the `UNPACR` that hands
/// `SrcA` to the Matrix Unit (T0), and the `MOVA2D`s of its rows, eight each, to `Dst` from row
/// `row` on, the wait for them and the bank's release (T1).
fn piece(input: Input, row: u32) -> (Instruction, Vec<Instruction>) {
    let (unpack, mut banks) = tt_isa::matrix::Banks::after_reset().unpack_a(UNPACK);
    let mut math = Vec::new();
    for at in (0..input.pieces().1 / 16).step_by(8) {
        let to = Mova2D {
            move8_rows: Bits::ONE,
            src_row: emit::src_row(at),
            dst_row: emit::dst_row(row + at),
            ..Mova2D::ZERO
        };
        let (mova, after) = banks.mova2d(to);
        math.push(mova);
        banks = after;
    }
    math.push(backend::wait_for_matrix(Before::EVERYTHING));
    math.push(banks.release_a().0);
    (unpack, math)
}

/// Chunks a BF16 tile is widened in, and the bytes of L1 each covers.
const CHUNKS: u32 = TILE_DATUMS / crate::datapath::BF16_CHUNK_DATUMS;
const CHUNK_BYTES: u64 = crate::datapath::BF16_CHUNK_DATUMS as u64 * 2;

/// The math role's start of a tile of a BF16 run: each chunk taken from the unpacker as it lands
/// and moved to its operand's `Dst` rows, `free` handed back after every chunk but the tile's
/// last (the packer hands back that one); the SFPU's program follows, with the operands in
/// `Dst`. As `bf16::expand`'s math role does each tile's eight.
fn widen_math(operands: Operands, input: Input, s: SfpuSemaphores) -> Vec<Instruction> {
    let rows = widened_rows(operands).expect("checked by the caller");
    let (pieces, datums) = input.pieces();
    let mut m = Vec::new();
    for (k, &row) in rows.iter().enumerate() {
        for c in 0..pieces {
            m.extend(sync::take(s.unpacked, Before::MATRIX));
            m.extend(piece(input, row + c * datums / 16).1);
            if !(k + 1 == rows.len() && c + 1 == pieces) {
                m.extend(sync::post_after(Unit::Matrix, s.free));
            }
        }
    }
    m
}

/// The unpack role's start: everything the unpacker's address generators read, set here -- a
/// kernel inherits the thread's ADCs from whatever ran before (a matmul leaves Z at its last
/// face), and a stale counter moves where a tile is read from (`tt-metal-comparison.md`,
/// G11) -- and its configuration: whole FP32 tiles into `Dst`, or a BF16 run's chunks into
/// `SrcA` (`datapath::bf16_chunk_config`, with the `Src` path's `ThreadConfig`).
fn unpack_prelude(layout: &Layout, input: Input) -> Vec<Instruction> {
    let mut unpack = if input.packed() {
        crate::datapath::src_thread_config()
    } else {
        thread_config()
    };
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    match input {
        Input::Fp32 => tile_unpack_config(&mut words, layout.a_at),
        Input::Bf16 => crate::datapath::bf16_chunk_config(&mut words, layout.a_at),
        Input::Bfp8 => crate::datapath::bfp8_tile_config(&mut words, layout.a_at),
    }
    unpack.extend(config_program(&words));
    unpack
}

/// The math role's start: a BF16 run's moves take the Matrix Unit's address counters and
/// modifiers as `bf16::expand`'s do (`matmul::math_prelude`, which leaves address modifier 0
/// stepping nothing, as the SFPU's `Dst` accesses take it).
fn math_prelude(bf16: bool) -> Vec<Instruction> {
    if bf16 {
        crate::matmul::math_prelude()
    } else {
        vec![state_id()]
    }
}

/// GPRs the looped roles keep their tiles' addresses in (`roles_looped`): clear of
/// `datapath::SCRATCH_GPR`, the matmul's 24..28, `local_movement`'s 12..16 and the
/// guard's reserved 61..64. Numbered apart on the unpack and pack threads although
/// each thread has its own.
const A_GPR: Gpr = Gpr::R32;
const B_GPR: Gpr = Gpr::R33;
/// [`Operands::RowBroadcast`]'s second face row.
const B_FACE1_GPR: Gpr = Gpr::R34;
const C_GPR: Gpr = Gpr::R35;
const UNPACK_STRIDE_GPR: Gpr = Gpr::R36;
const OUT_GPR: Gpr = Gpr::R37;
const STATUS_GPR: Gpr = Gpr::R38;
const PACK_STRIDE_GPR: Gpr = Gpr::R39;
/// A BF16 run's chunk being read, the step to the next chunk (256 bytes), and zero.
const CHUNK_GPR: Gpr = Gpr::R40;
const CHUNK_STRIDE_GPR: Gpr = Gpr::R41;
const NO_STEP_GPR: Gpr = Gpr::R42;

/// [`Layout::b_per`] where it changes anything: runs shorter than the whole.
fn b_per(layout: &Layout) -> Option<usize> {
    layout.b_per.filter(|&p| p > 0 && p < layout.tiles)
}

/// The roles with every tile's unpack and pack the same words, its addresses
/// stepped in GPRs a slot a tile, the tile's block stored once and repeated
/// (`crate::code::Loop`): a program's size is one tile's, whatever the run's
/// length (`docs/guide/traced-execution.md`). The unpackers and packer see the
/// same addresses, in the same order, as [`roles_unrolled`] gives them; the
/// math role is the same. `None` where there is nothing to repeat, or the run
/// is longer than one loop counts.
fn roles_looped(
    layout: &Layout,
    operands: Operands,
    math: &crate::code::Code,
    checked: bool,
    formats: Formats,
) -> Option<crate::code::LoopedRoles> {
    if layout.tiles < 2 {
        return None;
    }
    // Runs of `per` tiles, an item's `B` each ([`Layout::b_per`]): the tile's block repeats
    // `per` times inside a block that first moves `B` to the next item's, repeated an item.
    let per = b_per(layout);
    if per.is_some_and(|p| layout.tiles % p != 0) {
        return None;
    }
    crate::code::looped([
        looped_unpack(layout, operands, formats.input, per)?,
        math_role(layout, operands, math, formats.input),
        looped_pack(layout, checked, formats),
    ])
    .ok()
}

/// A slot in the 16-byte units an unpacker and the packer address L1 in.
const SLOT_STEP: u32 = (TILE_SLOT / 16) as u32;

/// `units` a slot back: where a stepped GPR starts, as the tile's block adds first.
fn a_slot_before(units: u32) -> u32 {
    units
        .checked_sub(SLOT_STEP)
        .expect("a slot below the arena")
}

/// [`roles_looped`]'s unpack role. `None` for operands that are not an item's `B` each.
fn looped_unpack(
    layout: &Layout,
    operands: Operands,
    input: Input,
    per: Option<usize>,
) -> Option<Code> {
    let base = |slot: u32| crate::datapath::slot_base_units(input.tile().l1(), slot);
    let set = |p: &mut Vec<Instruction>, gpr: Gpr, at: u32| {
        p.extend(backend::set_gpr(gpr, a_slot_before(base(at))));
    };
    let mut unpack = unpack_prelude(layout, input);
    unpack.extend(backend::set_gpr(UNPACK_STRIDE_GPR, SLOT_STEP));
    if input.packed() {
        let step = (CHUNK_BYTES / 16) as u32;
        unpack.extend(backend::set_gpr(CHUNK_STRIDE_GPR, step));
        unpack.extend(backend::set_gpr(NO_STEP_GPR, 0));
    }
    set(&mut unpack, A_GPR, layout.a_at);
    match (operands, layout.b_at) {
        // Held once, `B` is read from one slot and never stepped. It is moved a slot on at each
        // item's start, when an item has one slot of its own.
        (Operands::Binary | Operands::ColBroadcast, Some(b)) if layout.b_once && per.is_none() => {
            unpack.extend(backend::set_gpr(B_GPR, base(b)));
        }
        (Operands::Binary | Operands::ColBroadcast, Some(b)) => set(&mut unpack, B_GPR, b),
        (Operands::Ternary, Some(b)) => {
            match layout.b_once {
                true => unpack.extend(backend::set_gpr(B_GPR, base(b))),
                false => set(&mut unpack, B_GPR, b),
            }
            let c = layout.c_at.expect("a ternary layout has C slots");
            set(&mut unpack, C_GPR, c);
        }
        (Operands::RowBroadcast, Some(b)) => {
            // Row 0 of faces 0 and 1: datums 0..16 and 256..272. Stepped a tile
            // whatever `b_once` says, as `roles_unrolled` reads it.
            set(&mut unpack, B_GPR, b);
            set(&mut unpack, B_FACE1_GPR, b + 4 * 256);
        }
        (Operands::Unary, _) => {}
        _ => panic!("{operands:?} with no B slots"),
    }
    let item_block = unpack.len();
    if per.is_some() {
        unpack.push(backend::wait_for_unpacker0(Before::CONFIG));
        match (operands, layout.b_at) {
            // `step38_gpr_add`, as a tile's base steps.
            (Operands::Binary | Operands::ColBroadcast, Some(_)) if layout.b_once => {
                unpack.push(backend::add_gprs(B_GPR, UNPACK_STRIDE_GPR, B_GPR));
            }
            (Operands::Binary | Operands::ColBroadcast, Some(b)) => set(&mut unpack, B_GPR, b),
            (Operands::RowBroadcast, Some(b)) => {
                set(&mut unpack, B_GPR, b);
                set(&mut unpack, B_FACE1_GPR, b + 4 * 256);
            }
            _ => return None,
        }
    }
    let tile_block = unpack.len();
    unpack.extend(if input.packed() {
        stepped_chunks(layout, operands, input)
    } else {
        stepped_tiles(layout, operands)
    });
    let tiles = layout.tiles;
    let mut loops = vec![Loop::since(tile_block, &unpack, per.unwrap_or(tiles))];
    loops.extend(per.map(|per| Loop::since(item_block, &unpack, tiles / per)));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    Some(Code { ins: unpack, loops })
}

/// What steps `B`'s base a tile: nothing where one slot holds it for all of them.
fn b_step(layout: &Layout) -> Option<Gpr> {
    (!layout.b_once).then_some(UNPACK_STRIDE_GPR)
}

/// A tile's FP32 operands into `Dst`, each base stepped a slot first.
fn stepped_tiles(layout: &Layout, operands: Operands) -> Vec<Instruction> {
    use crate::datapath::unpack_datums_to_dst_gpr;
    let step = Some(UNPACK_STRIDE_GPR);
    let mut unpack: Vec<Instruction> = sync::take(layout.sems.free, Before::UNPACKER).into();
    unpack.extend(unpack_datums_to_dst_gpr(A_GPR, step, TILE_DATUMS, A_ROW));
    match operands {
        Operands::Binary | Operands::ColBroadcast => {
            let step = b_step(layout);
            unpack.extend(unpack_datums_to_dst_gpr(B_GPR, step, TILE_DATUMS, B_ROW));
        }
        Operands::Ternary => {
            let b_step = b_step(layout);
            unpack.extend(unpack_datums_to_dst_gpr(B_GPR, b_step, TILE_DATUMS, B_ROW));
            unpack.extend(unpack_datums_to_dst_gpr(C_GPR, step, TILE_DATUMS, C_ROW));
        }
        Operands::RowBroadcast => {
            for (face, gpr) in [(0, B_GPR), (1, B_FACE1_GPR)] {
                for r in 0..4 {
                    // Each face row's base steps once a tile, at its first unpack.
                    let step = if r == 0 { step } else { None };
                    let row = B_ROW + 4 * face + r;
                    unpack.extend(unpack_datums_to_dst_gpr(gpr, step, 16, row));
                }
            }
        }
        Operands::Unary => {}
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, layout.sems.unpacked));
    unpack
}

/// A tile's packed operands into `SrcA`, each in chunks: a chunk's base is the tile's (stepped a tile
/// first, unless held once) plus 256 bytes a chunk.
fn stepped_chunks(layout: &Layout, operands: Operands, input: Input) -> Vec<Instruction> {
    let step = Some(UNPACK_STRIDE_GPR);
    let mut tiles = vec![(A_GPR, step)];
    match operands {
        Operands::Binary | Operands::ColBroadcast => tiles.push((B_GPR, b_step(layout))),
        Operands::Ternary => tiles.extend([(B_GPR, b_step(layout)), (C_GPR, step)]),
        _ => {}
    }
    let mut unpack = Vec::new();
    for (gpr, step) in tiles {
        for c in 0..input.pieces().0 {
            unpack.extend(sync::take(layout.sems.free, Before::UNPACKER));
            let mut adds = Vec::new();
            if c == 0 {
                adds.extend(step.map(|stride| (gpr, stride, gpr)));
                adds.push((CHUNK_GPR, NO_STEP_GPR, gpr));
            } else {
                adds.push((CHUNK_GPR, CHUNK_STRIDE_GPR, CHUNK_GPR));
            }
            unpack.extend(crate::datapath::unpack_src_chunk_gpr(
                &adds,
                CHUNK_GPR,
                input.pieces().1,
                piece(input, 0).0,
            ));
            unpack.extend(sync::post_after(Unit::Unpacker0, layout.sems.unpacked));
        }
    }
    unpack
}

/// The math role: `math` on each of the run's tiles.
fn math_role(layout: &Layout, operands: Operands, math: &Code, input: Input) -> Code {
    let mut m = Code::plain(math_prelude(input.packed()));
    math_tiles(&mut m, layout, operands, (math, layout.tiles), input);
    m
}

/// Adds `math` run on each of the next `tiles` tiles.
fn math_tiles(
    m: &mut Code,
    layout: &Layout,
    operands: Operands,
    (math, tiles): (&Code, usize),
    input: Input,
) {
    let (block, outer) = (m.ins.len(), m.loops.len());
    if input.packed() {
        m.ins.extend(widen_math(operands, input, layout.sems));
    } else {
        m.ins.extend(sync::take(layout.sems.unpacked, Before::SFPU));
    }
    m.append(math);
    m.ins
        .extend(sync::post_after(Unit::Sfpu, layout.sems.computed));
    if tiles > 1 {
        m.loops.insert(outer, Loop::since(block, &m.ins, tiles));
    }
}

/// [`roles_looped`]'s pack role.
fn looped_pack(layout: &Layout, checked: bool, formats: Formats) -> Code {
    use crate::datapath::{pack_dest_units, pack_tile_from_dst_gpr, pack_tile_from_dst_gpr_as};
    if !checked {
        let run = PackRun {
            format: formats.pack(),
            ..PackRun::slots(layout.out_at, layout.tiles, OUT_ROW)
        };
        let mut pack = Code::plain(vec![state_id()]);
        pack.append(&run.handed_over(layout.sems.computed, layout.sems.free));
        pack.ins.push(backend::wait_for_packer(Before::EVERYTHING));
        return pack;
    }
    // A tile's status follows it: two places in `Dst`, two in L1.
    let step = Some(PACK_STRIDE_GPR);
    let to = |at: u32| a_slot_before(pack_dest_units(at + SLOT_DATA));
    let mut pack = vec![state_id()];
    pack.extend(backend::set_gpr(PACK_STRIDE_GPR, SLOT_STEP));
    pack.extend(backend::set_gpr(OUT_GPR, to(layout.out_at)));
    let status = layout.c_at.expect("domain status slots");
    pack.extend(backend::set_gpr(STATUS_GPR, to(status)));
    let block = pack.len();
    pack.extend(sync::take(layout.sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        step,
        OUT_ROW,
        formats.pack(),
    ));
    pack.extend(pack_tile_from_dst_gpr(STATUS_GPR, step, C_ROW));
    pack.extend(sync::post_after(Unit::Packer, layout.sems.free));
    let loops = vec![Loop::since(block, &pack, layout.tiles)];
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    Code { ins: pack, loops }
}

/// [`roles_code_as`] with a program of its own for each stretch of the run: `math` is each stretch's
/// program and its tiles, in order, `layout.tiles` of them together. What one stretch leaves in the
/// `Dst` rows no operand is unpacked to ([`SPILL_ROW`] on) the next finds there: a first tile kept
/// for the run, a sum over its tiles packed as a last one. `None` as [`roles_looped`].
pub(crate) fn roles_staged(
    layout: &Layout,
    operands: Operands,
    math: &[(Code, usize)],
    formats: Formats,
) -> Option<crate::code::LoopedRoles> {
    assert_eq!(
        math.iter().map(|m| m.1).sum::<usize>(),
        layout.tiles,
        "a program for every tile"
    );
    let any = Code::plain(vec![tt_isa::sfpu::nop()]);
    let ([unpack, _, pack], [unpack_loops, _, pack_loops]) =
        roles_looped(layout, operands, &any, false, formats)?;
    let mut m = Code::plain(math_prelude(formats.input.packed()));
    for (code, tiles) in math.iter().filter(|m| m.1 > 0) {
        math_tiles(&mut m, layout, operands, (code, *tiles), formats.input);
    }
    let unpack = Code {
        ins: unpack,
        loops: unpack_loops,
    };
    let pack = Code {
        ins: pack,
        loops: pack_loops,
    };
    let roles = crate::code::looped([unpack, m, pack]).ok()?;
    let most = tt_isa::mailbox::PROGRAM_MAX as usize;
    roles
        .0
        .iter()
        .all(|role| role.len() <= most)
        .then_some(roles)
}

/// The roles with every tile's unpack and pack written out, its addresses
/// immediates: only the math role repeats.
fn roles_unrolled(
    layout: &Layout,
    operands: Operands,
    math: &crate::code::Code,
    checked: bool,
    formats: Formats,
) -> crate::code::LoopedRoles {
    let s = layout.sems;
    let per = b_per(layout);
    // Tile `n`'s `B` slot ([`Layout::b_per`]); a row broadcast steps a tile whatever `b_once`
    // says.
    let b_index = |n: usize, once: bool| match (once, per) {
        (true, Some(p)) => n / p,
        (true, None) => 0,
        (false, Some(p)) => n % p,
        (false, None) => n,
    };
    let b_slot = |base: u32, n: usize| slot(base, b_index(n, layout.b_once));
    let input = formats.input;
    let bf16 = input.packed();

    let mut unpack = unpack_prelude(layout, input);
    let mut pack = vec![state_id()];
    for n in 0..layout.tiles {
        if bf16 {
            let mut tiles = vec![slot(layout.a_at, n)];
            match (operands, layout.b_at) {
                (Operands::Binary | Operands::ColBroadcast, Some(b)) => tiles.push(b_slot(b, n)),
                (Operands::Ternary, Some(b)) => {
                    let c = layout.c_at.expect("a ternary layout has C slots");
                    tiles.extend([b_slot(b, n), slot(c, n)]);
                }
                (Operands::Unary, _) => {}
                _ => panic!("{operands:?} with no B slots"),
            }
            for at in tiles {
                for c in 0..input.pieces().0 {
                    unpack.extend(sync::take(s.free, Before::UNPACKER));
                    unpack.extend(crate::datapath::unpack_src_chunk(
                        input.tile().image_at(at.into()) + u64::from(c) * CHUNK_BYTES,
                        input.pieces().1,
                        piece(input, 0).0,
                    ));
                    unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
                }
            }
        } else {
            unpack.extend(sync::take(s.free, Before::UNPACKER));
            unpack.extend(unpack_tile_to_dst(slot(layout.a_at, n), A_ROW));
        }
        match (operands, layout.b_at) {
            _ if bf16 => {}
            (Operands::Binary | Operands::ColBroadcast, Some(b)) => {
                unpack.extend(unpack_tile_to_dst(b_slot(b, n), B_ROW));
            }
            (Operands::Ternary, Some(b)) => {
                unpack.extend(unpack_tile_to_dst(b_slot(b, n), B_ROW));
                let c = layout.c_at.expect("a ternary layout has C slots");
                unpack.extend(unpack_tile_to_dst(slot(c, n), C_ROW));
            }
            (Operands::RowBroadcast, Some(b)) => {
                // Row 0 of faces 0 and 1: datums 0..16 and 256..272.
                for (face, first) in [(0, 0), (1, 256)] {
                    for r in 0..4 {
                        unpack.extend(unpack_datums_to_dst(
                            slot(b, b_index(n, false)),
                            first,
                            16,
                            B_ROW + 4 * face + r,
                        ));
                    }
                }
            }
            (Operands::Unary, _) => {}
            _ => panic!("{operands:?} with no B slots"),
        }
        if !bf16 {
            unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
        }

        pack.extend(sync::take(s.computed, Before::PACKER));
        pack.extend(crate::datapath::pack_tile_from_dst_as(
            slot(layout.out_at, n) + SLOT_DATA,
            OUT_ROW,
            formats.pack(),
        ));
        if checked {
            pack.extend(pack_tile_from_dst(
                slot(layout.c_at.expect("domain status slots"), n) + SLOT_DATA,
                C_ROW,
            ));
        }
        pack.extend(sync::post_after(Unit::Packer, s.free));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    let math = math_role(layout, operands, math, input);
    (
        [unpack, math.ins, pack],
        [Vec::new(), math.loops, Vec::new()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::code::transfers as evaluate;

    /// The looped roles present every unpack and pack the configuration the
    /// unrolled ones do, and are otherwise the same stream, for every operand
    /// kind and run length; and their stored size does not grow with the run.
    #[test]
    fn looped_roles_unpack_and_pack_what_the_unrolled_ones_do() {
        let math = crate::code::Code::plain(vec![tt_isa::sfpu::nop(); 3]);
        let stored = |code: &[Instruction], loops: &[crate::code::Loop]| {
            crate::code::Code {
                ins: code.to_vec(),
                loops: loops.to_vec(),
            }
            .stored()
            .unwrap()
            .0
            .len()
        };
        let cases = [
            (Operands::Unary, false, false),
            (Operands::Binary, false, false),
            (Operands::Binary, false, true),
            (Operands::RowBroadcast, false, false),
            (Operands::ColBroadcast, false, false),
            (Operands::ColBroadcast, true, false),
            (Operands::Ternary, false, false),
            (Operands::Ternary, true, false),
        ];
        let bf16 = |out| Formats {
            input: Input::Bf16,
            out,
        };
        let formats = [Formats::FP32, bf16(Out::Bf16), bf16(Out::Bf16AsFp32)];
        let cases = cases
            .into_iter()
            .flat_map(|c| formats.map(|f| (c, f)))
            .filter(|&((operands, _, checked), f)| {
                f == Formats::FP32 || (!checked && widened_rows(operands).is_some())
            });
        for ((operands, b_once, checked), formats) in cases {
            let mut sizes = Vec::new();
            // A checked op packs its status to the `C` slots.
            let planned = if checked { Operands::Ternary } else { operands };
            for tiles in [2, 3, 7, 32, 64].map(|n| n.min(max_tiles(planned))) {
                let mut layout = plan_layout(tiles, planned).unwrap();
                layout.b_once = b_once;
                let (looped, loops) = roles_looped(&layout, operands, &math, checked, formats)
                    .expect("a loop counts it");
                let (unrolled, unrolled_loops) =
                    roles_unrolled(&layout, operands, &math, checked, formats);
                for t in 0..3 {
                    let expand = |ins: &[Instruction], ls: &[crate::code::Loop]| {
                        crate::code::Code {
                            ins: ins.to_vec(),
                            loops: ls.to_vec(),
                        }
                        .expand()
                    };
                    let (a, b) = (
                        evaluate(&expand(&looped[t], &loops[t])),
                        evaluate(&expand(&unrolled[t], &unrolled_loops[t])),
                    );
                    let what = format!(
                        "{operands:?} b_once {b_once} checked {checked} {formats:?}, {tiles} \
                         tiles, role {t}"
                    );
                    assert_eq!(a.0.len(), b.0.len(), "{what}: unpacks and packs");
                    for (n, (x, y)) in a.0.iter().zip(&b.0).enumerate() {
                        // The looped roles also stage their GPRs' values nowhere in
                        // `Config`: every word the unrolled roles wrote must agree.
                        for (addr, v) in y {
                            assert_eq!(x.get(addr), Some(v), "{what}: transfer {n}, word {addr}");
                        }
                    }
                    assert_eq!(a.1, b.1, "{what}: the stream outside the addresses");
                }
                sizes.push(std::array::from_fn::<_, 3, _>(|t| {
                    stored(&looped[t], &loops[t])
                }));
            }
            assert!(
                sizes.windows(2).all(|w| w[0] == w[1]),
                "{operands:?}: stored words by run length {sizes:?}"
            );
        }
    }

    /// Runs of items each with its own `B` ([`Layout::b_per`]): the looped and unrolled roles
    /// unpack and pack what each item's run alone would, in turn -- an item's column its own one
    /// slot, a shared row's run of slots read again by every item -- and the looped roles' stored
    /// size does not grow with the items. **Negative control:** the same runs with `B` as
    /// `b_once` alone says (every item reading the first item's column, or a row stepped past its
    /// run) unpack from other addresses.
    #[test]
    fn items_read_their_own_b() {
        let math = crate::code::Code::plain(vec![tt_isa::sfpu::nop(); 3]);
        let expand = |ins: &[Instruction], ls: &[crate::code::Loop]| {
            crate::code::Code {
                ins: ins.to_vec(),
                loops: ls.to_vec(),
            }
            .expand()
        };
        let bf16 = Formats {
            input: Input::Bf16,
            out: Out::Bf16AsFp32,
        };
        let cases = [
            (Operands::ColBroadcast, true, Formats::FP32),
            (Operands::ColBroadcast, true, bf16),
            (Operands::Binary, true, Formats::FP32),
            (Operands::Binary, false, Formats::FP32),
            (Operands::RowBroadcast, false, Formats::FP32),
        ];
        for (operands, b_once, formats) in cases {
            if formats.input.packed() && widened_rows(operands).is_none() {
                continue;
            }
            let mut sizes = Vec::new();
            for (per, items) in [(1, 2), (2, 2), (2, 9), (4, 3), (16, 2), (3, 5)] {
                let tiles = per * items;
                let mut layout = plan_layout(tiles, operands).unwrap();
                layout.b_once = b_once;
                layout.b_per = Some(per);
                let what = format!("{operands:?} b_once {b_once} {formats:?}, {items} x {per}");
                // Each item alone, its slots where the run puts them.
                let mut want: Vec<_> = Vec::new();
                for g in 0..items {
                    let a_by = slot(0, g * per);
                    let b_by = match (operands, b_once) {
                        (Operands::RowBroadcast, _) | (_, false) => 0,
                        (_, true) => slot(0, g),
                    };
                    let alone = Layout {
                        tiles: per,
                        a_at: layout.a_at + a_by,
                        b_at: layout.b_at.map(|b| b + b_by),
                        out_at: layout.out_at + a_by,
                        b_per: None,
                        ..layout.clone()
                    };
                    let (code, loops) = roles_unrolled(&alone, operands, &math, false, formats);
                    want.push(std::array::from_fn::<_, 3, _>(|t| {
                        evaluate(&expand(&code[t], &loops[t])).0
                    }));
                }
                let (unrolled, unrolled_loops) =
                    roles_unrolled(&layout, operands, &math, false, formats);
                let looped = roles_looped(&layout, operands, &math, false, formats);
                if tiles >= 2 {
                    assert!(looped.is_some(), "{what}: a loop counts it");
                }
                for t in [0, 2] {
                    let want: Vec<_> = want.iter().flat_map(|w| w[t].clone()).collect();
                    let got = evaluate(&expand(&unrolled[t], &unrolled_loops[t])).0;
                    assert_eq!(got, want, "{what}: unrolled role {t}, each item alone");
                    if let Some((code, loops)) = &looped {
                        let got = evaluate(&expand(&code[t], &loops[t])).0;
                        assert_eq!(got.len(), want.len(), "{what}: looped role {t}");
                        for (n, (x, y)) in got.iter().zip(&want).enumerate() {
                            for (addr, v) in y {
                                assert_eq!(
                                    x.get(addr),
                                    Some(v),
                                    "{what}: looped role {t}, transfer {n}, word {addr}"
                                );
                            }
                        }
                    }
                }
                if let Some((code, loops)) = &looped {
                    if items == 2 {
                        sizes.push((
                            per,
                            std::array::from_fn::<_, 3, _>(|t| {
                                crate::code::Code {
                                    ins: code[t].clone(),
                                    loops: loops[t].clone(),
                                }
                                .stored()
                                .unwrap()
                                .0
                                .len()
                            }),
                        ));
                    }
                }
                // The control: `B` as `b_once` alone says.
                if items > 1 {
                    let plain = Layout {
                        b_per: None,
                        ..layout
                    };
                    let (code, loops) = roles_unrolled(&plain, operands, &math, false, formats);
                    let got = evaluate(&expand(&code[0], &loops[0])).0;
                    let want: Vec<_> = want.iter().flat_map(|w| w[0].clone()).collect();
                    assert_ne!(got, want, "{what}: the control reads the same B");
                }
            }
            // Past one tile an item, a looped run's stored size is an item's, whatever `per`.
            let multi: Vec<_> = sizes.iter().filter(|(p, _)| *p > 1).map(|s| s.1).collect();
            assert!(
                multi.windows(2).all(|w| w[0] == w[1]),
                "{operands:?}: stored words by run length {sizes:?}"
            );
        }
    }

    /// The evaluator sees a stride off by a slot: the looped roles with their
    /// stride wrong unpack from other addresses than the unrolled ones.
    #[test]
    fn the_evaluator_sees_a_wrong_stride() {
        let math = crate::code::Code::plain(vec![tt_isa::sfpu::nop()]);
        let layout = plan_layout(4, Operands::Binary).unwrap();
        let (mut looped, loops) =
            roles_looped(&layout, Operands::Binary, &math, false, Formats::FP32).unwrap();
        let wrong = tt_isa::backend::set_gpr(UNPACK_STRIDE_GPR, 2 * 260);
        let at = looped[0]
            .windows(2)
            .position(|w| w == tt_isa::backend::set_gpr(UNPACK_STRIDE_GPR, 260))
            .expect("the stride is set");
        looped[0][at..at + 2].copy_from_slice(&wrong);
        let (unrolled, _) = roles_unrolled(&layout, Operands::Binary, &math, false, Formats::FP32);
        let a = evaluate(
            &crate::code::Code {
                ins: looped[0].clone(),
                loops: loops[0].clone(),
            }
            .expand(),
        );
        let b = evaluate(&unrolled[0]);
        assert_ne!(a.0, b.0);
    }

    /// The SFPU kernel's semaphores agree with a matmul's on every one they
    /// share, so the two alternate on a tile with no setup between them.
    #[test]
    fn the_semaphores_agree_with_a_matmul_s() {
        let (_, matmul) = crate::matmul::MatmulSemaphores::alone();
        for operands in [
            Operands::Unary,
            Operands::Binary,
            Operands::RowBroadcast,
            Operands::ColBroadcast,
            Operands::Ternary,
        ] {
            let sfpu = plan_layout(8, operands).unwrap().init;
            for m in &matmul {
                assert!(
                    sfpu.iter().all(|s| s.0 != m.0 || s == m),
                    "{operands:?}: {sfpu:?} against {matmul:?}"
                );
            }
        }
    }
}
