//! A causal depthwise 1-D convolution of a `[t, c]` F32 sequence after the `past = (k - 1) d`
//! rows a `[past, c]` state carries, with `k` taps (`[k, c]`) at dilation `d`, as one
//! op: `y[i] = sum_j taps[j] [state, x][i + j d]`, in tap order
//! (`(x0 w0 + x1 w1) + ...`), then an [`Epilogue`]. Bit for bit the composition it replaces -- a
//! `cat` of the window, a slice, a product and a sum per tap, then the epilogue's own ops --
//! because every product, sum and epilogue is the instruction sequence those ops' programs run
//! (`sfpu::ops`), on the same operands in the same order; only the window is never materialized.
//!
//! Each output tile `(i, j)` needs tap `j`'s input shifted down by `s_j = (k - 1 - j) d` rows:
//! tile row `i` of `x` and the `s_j` last rows of tile row `i - 1` (or of the state, for the first
//! tile row). The mover reads whole tiles -- a column of them down the sequence, the one before
//! the run and the taps' tile -- and unpacker 0 lays each shifted operand into `Dst` from them as
//! at most eight runs of whole face rows, each aimed by address counters alone (`X` the first
//! and last datum, channel 0's `Z` the source tile, channel 1's `Y` the `Dst` row): four words a
//! run, no configuration write (`probe_conv_shift`, card 0: a kernel-4 window in 306 cycles a
//! tile, bit exact). The source tiles sit a slot apart, so the descriptor's `XDim` is a slot's
//! datums ([`SLOT_DATUMS`]) and `FirstDatum = Z * XDim + X` steps whole slots
//! (`UNPACR_Regular.md`); one base register write a tile moves the pair `(previous, current)`
//! along the column.
//!
//! One program per `(k, d, epilogue)` and run length, never per sequence length or width: a job
//! is a run of tiles down one tile column, its length chosen so the units are evenly loaded, and
//! the first run of each column takes its previous rows from the state.
use std::sync::Arc;
use tt_isa::constant;

use tt_isa::dm::words;
use tt_isa::{
    backend::{self, set_gpr, Before, ConfigWord, ConfigWords, Gpr},
    cfg::generated::{thcon, unpack1},
    dm::{record, TILE_DATA, TILE_SLOT},
    isa::{generated::typed, Bits, Instruction},
    sync::{self, Unit},
};

use crate::{
    code::{Code, Loop, Programs},
    datapath::{
        clear_unpacker0_adcs, config_program, flat_descriptor, gpr_settled, pack_dest_units,
        pack_tile_from_dst_gpr, set_adc_x_unpack, state_id, thread_config, tile_base_units,
        unpack_config, unpack_instruction, DST_BASE,
    },
    emit,
    l1::Requirements,
    memo::{KeptPrograms, Scalar},
    sfpu::{
        kernel::{SfpuSemaphores, A_ROW, OUT_ROW, SPILL_ROW},
        ops::{code_for, kind_sfpu, Broadcast},
        Format, LReg, LoopPolicy, Program,
    },
    tensor::{
        DramAlloc, DramTensor, Elem, OpPadding, Pad, PadNeed, Result, Step, TensorError, Work,
    },
};

/// Most taps: each tap's shifted operand is one 64-row `Dst` slot, below [`SPILL_ROW`].
pub const MAX_KERNEL: usize = 4;
/// Most rows a state carries: the shifted rows come from the one tile row before.
pub const MAX_PAST: usize = 32;
/// Datums from one tile slot's data to the next's: the flat descriptor's `XDim`, so channel 0's
/// `Z` names a slot.
pub const SLOT_DATUMS: u32 = (TILE_SLOT / 4) as u32;
const _: () = assert!(SLOT_DATUMS as u64 * 4 == TILE_SLOT);
/// Where the taps lie in `Dst`, row-broadcast as `sfpu::kernel::Operands::RowBroadcast` lays a
/// row: tap `j`'s columns `0..16` in rows `TAP_ROW + 8 j + 0..4`, `16..32` in `+ 4..8`. Above
/// the epilogue's spill rows, which no other role touches; laid once a job.
pub const TAP_ROW: u32 = SPILL_ROW + 64;
const _: () = assert!(TAP_ROW + 8 * MAX_KERNEL as u32 <= 512);
/// Most tiles a run's loops repeat (`mailbox::loops`).
pub const MAX_RUN: usize = 128;

/// GPRs: the unpacker's tile pair base and its step, the packer's output and its step (as
/// `sfpu::kernel`'s looped roles number them).
const BASE_GPR: Gpr = Gpr::R32;
const UNPACK_STRIDE_GPR: Gpr = Gpr::R36;
const OUT_GPR: Gpr = Gpr::R37;
const PACK_STRIDE_GPR: Gpr = Gpr::R39;

/// What follows the sum, each the composition's own op on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Epilogue {
    /// The sum.
    None,
    /// `silu(sum)`: `sigmoid` then the product, `kind_sfpu::SILU`'s program (Gated DeltaNet's
    /// and Qwen4's n-gram convolutions).
    Silu,
    /// `(sum + x) / scale`: `ADD` then `DIV_SCALAR`'s program (Inkling's residual convolution).
    Residual(f32),
}

impl Epilogue {
    fn program(self) -> Option<Code> {
        let (kind, scalar) = match self {
            Epilogue::None => return None,
            Epilogue::Silu => (kind_sfpu::SILU, 0.0),
            Epilogue::Residual(scale) => (kind_sfpu::DIV_SCALAR, scale),
        };
        Some(
            code_for(kind, [scalar, 0.0], Broadcast::None)
                .expect("a unary kind")
                .1,
        )
    }
}

/// The op's geometry, checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub t: usize,
    pub c: usize,
    pub kernel: usize,
    pub dilation: usize,
}

impl Geometry {
    pub fn past(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Tap `j`'s shift: the rows its input lags the output.
    pub fn shift(&self, j: usize) -> usize {
        (self.kernel - 1 - j) * self.dilation
    }
}

/// Whether the op takes `kernel` taps at `dilation`: `2..=MAX_KERNEL` taps, a state of at most
/// [`MAX_PAST`] rows.
pub fn takes(kernel: usize, dilation: usize) -> bool {
    (2..=MAX_KERNEL).contains(&kernel)
        && dilation >= 1
        && (kernel - 1)
            .checked_mul(dilation)
            .is_some_and(|p| p <= MAX_PAST)
}

/// The output's padding is whatever the input's padding computed to: undefined.
pub struct ConvPadding;
impl OpPadding for ConvPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Undefined
    }
}

/// Columns `first..first + cols` of a tensor, read where they lie: a column slice of a wider
/// tensor (Gated DeltaNet's convolution inputs are the first `conv_dim` columns of its joined
/// input projection), which the op reads through the tensor's own reference at a tile column
/// offset instead of a copy of the slice. `first` starts a tile column, and the window ends at
/// one or at the tensor's last column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cols {
    pub first: usize,
    pub cols: usize,
}

impl Cols {
    /// `x`'s window: the first tile column and the width, checked. `None` is all of `x`.
    pub fn of(window: Option<Cols>, x: &DramTensor) -> Result<(usize, usize)> {
        let Some(Cols { first, cols }) = window else {
            return Ok((0, x.cols));
        };
        let end = first + cols;
        if first % 32 != 0 || cols == 0 || end > x.cols || (end % 32 != 0 && end != x.cols) {
            return Err(TensorError::Shape(format!(
                "columns {first}..{end} of [{}, {}] are not whole tile columns",
                x.rows, x.cols
            )));
        }
        if x.placement.layout() != crate::tensor::Layout::Interleaved {
            return Err(TensorError::Shape(
                "a column window of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        Ok((first / 32, cols))
    }
}

fn geometry(
    x: &DramTensor,
    cols: usize,
    state: &DramTensor,
    taps: &DramTensor,
    dilation: usize,
) -> Result<Geometry> {
    for (what, t) in [("input", x), ("state", state), ("taps", taps)] {
        t.expect(&format!("causal convolution {what}"), Elem::F32)?;
    }
    let g = Geometry {
        t: x.rows,
        c: cols,
        kernel: taps.rows,
        dilation,
    };
    if !takes(g.kernel, dilation) {
        return Err(TensorError::Shape(format!(
            "a causal convolution of {} taps at dilation {dilation}: the op takes 2..={MAX_KERNEL} \
             taps carrying at most {MAX_PAST} rows",
            g.kernel
        )));
    }
    if taps.cols != g.c || state.cols != g.c || state.rows != g.past() {
        return Err(TensorError::Shape(format!(
            "a causal convolution of [{}, {}] needs taps [{}, {}] (got [{}, {}]) and a state [{}, \
             {}] (got [{}, {}])",
            g.t,
            g.c,
            g.kernel,
            g.c,
            taps.rows,
            taps.cols,
            g.past(),
            g.c,
            state.rows,
            state.cols
        )));
    }
    Ok(g)
}

/// One unpack: `count` datums of slot `z` (from the pair's base) from datum `first`, into `Dst`
/// from row `dst_row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run {
    pub z: u32,
    pub first: u32,
    pub count: u32,
    pub dst_row: u32,
}

/// Where window time row `u` is (`32..64` the current tile, slot 1): the previous tile's row in
/// slot 0, or, for a sequence's first tile row (`carried`), the state's, whose `past` rows lead.
fn source(u: usize, past: usize, carried: bool) -> (u32, usize) {
    match (u >= 32, carried) {
        (true, _) => (1, u - 32),
        (false, false) => (0, u),
        (false, true) => {
            assert!(u >= 32 - past, "row {u} is before the {past} carried rows");
            (0, u - (32 - past))
        }
    }
}

/// The unpacks that lay the current tile row shifted down by `s` (`out[r] = window[32 + r - s]`)
/// into the `Dst` slot at `slot`: each output face's rows split where the source crosses a face,
/// adjacent runs merged where both source and destination continue. At most eight.
pub fn runs(s: usize, past: usize, carried: bool, slot: u32) -> Vec<Run> {
    assert!(s <= past.max(if carried { 0 } else { 32 }));
    let mut out: Vec<Run> = Vec::new();
    for f in 0..4 {
        let (half_r, half_c) = (f / 2, f % 2);
        for i in 0..16 {
            let (z, r) = source(32 + 16 * half_r + i - s, past, carried);
            let first = (((r / 16) * 2 + half_c) * 256 + (r % 16) * 16) as u32;
            let dst_row = slot + (f * 16 + i) as u32;
            if let Some(last) = out.last_mut() {
                if last.z == z
                    && last.first + last.count == first
                    && last.dst_row + last.count / 16 == dst_row
                {
                    last.count += 16;
                    continue;
                }
            }
            out.push(Run {
                z,
                first,
                count: 16,
                dst_row,
            });
        }
    }
    out
}

/// The taps' tile (slot 0 from the base) laid as row broadcasts at [`TAP_ROW`].
fn tap_runs(kernel: usize) -> Vec<Run> {
    let mut out = Vec::new();
    for j in 0..kernel as u32 {
        for face in 0..2 {
            for r in 0..4 {
                out.push(Run {
                    z: 0,
                    first: face * 256 + j * 16,
                    count: 16,
                    dst_row: TAP_ROW + 8 * j + 4 * face + r,
                });
            }
        }
    }
    out
}

/// `SETADC` of one unpacker-0 counter of `channel`: `xyzw` is 0 to 3 for X, Y, Z, W.
fn set_adc(channel: Bits<1>, xyzw: Bits<2>, value: u32) -> Instruction {
    typed::Setadc {
        u0: Bits::ONE,
        channel,
        xyzw,
        new_value: Bits::new(value).expect("a counter takes eighteen bits"),
        ..typed::Setadc::ZERO
    }
    .encode()
}

/// One run's four words: the datums, the `Dst` row, the slot, the unpack. Back to back with the
/// run before: the counters each unpack takes are latched at issue (card 0, `probe_conv_shift`).
fn run_words(r: Run) -> [Instruction; 4] {
    [
        set_adc_x_unpack(r.first, r.first + r.count - 1),
        set_adc(Bits::ONE, Bits::ONE, r.dst_row),
        set_adc(Bits::ZERO, Bits::of::<2>(), r.z),
        unpack_instruction(),
    ]
}

/// Where a job's tiles are in L1, and its semaphores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Tiles a job computes, at most.
    pub run: usize,
    /// The taps' tile.
    pub taps_at: u64,
    /// The previous tile row's tile (or the state's), then the run's `run` input tiles.
    pub window_at: u64,
    /// The packer's output slots.
    pub out_at: u64,
    pub sems: SfpuSemaphores,
    pub init: Vec<crate::runtime::SemaphoreInit>,
}

/// What a job of `run` tiles needs, its semaphores numbered as an SFPU kernel's are.
pub fn requirements(run: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("conv taps slot", TILE_SLOT, align, 0..1);
    req.scratch(
        "conv window slots",
        (run as u64 + 1) * TILE_SLOT,
        align,
        0..1,
    );
    req.scratch("conv output slots", run as u64 * TILE_SLOT, align, 0..1);
    req.semaphore("sfpu unpacked", 0, 0..1);
    req.semaphore("sfpu Dst free", 1, 0..1);
    req.semaphore("sfpu computed", 0, 0..1);
    req
}

/// Plan a job of `run` tiles in the data arena.
pub fn plan_layout(run: usize) -> Result<Layout> {
    let req = Arc::new(requirements(run));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    Ok(Layout {
        run,
        taps_at: l1.addr("conv taps slot"),
        window_at: l1.addr("conv window slots"),
        out_at: l1.addr("conv output slots"),
        sems: SfpuSemaphores {
            unpacked: l1.semaphore("sfpu unpacked"),
            computed: l1.semaphore("sfpu computed"),
            free: l1.semaphore("sfpu Dst free"),
        },
        init: l1.semaphore_init(),
    })
}

/// Most tiles a job may hold in the data arena: `2 run + 2` slots.
pub fn max_run() -> usize {
    // Two slots of slack for the planner's alignment.
    let slots = (crate::l1::arena().len() / TILE_SLOT) as usize;
    (slots.saturating_sub(4) / 2).min(MAX_RUN)
}

/// The math role's program for one tile: each row group's products and sums in tap order, the
/// sum (plus `x`, for the residual form) stored where the epilogue reads it, then the epilogue.
pub fn tile_math(kernel: usize, epilogue: Epilogue) -> Code {
    let tail = epilogue.program();
    let to = if tail.is_some() { A_ROW } else { OUT_ROW };
    let residual = matches!(epilogue, Epilogue::Residual(_));
    // The taps' rows depend on the group's face: unrolled, as a row broadcast's program is.
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.for_each_row_group(64, |p, o| {
        let tap = |j: usize| TAP_ROW + 8 * j as u32 + 4 * ((o / 16) % 2) + (o & 2);
        // `MUL`'s `x * w` (`ops::binary_body`), then `ADD`'s `acc + x * w`, the left operand
        // the running sum, as `out + slice * tap` computes it. Each product and sum stays in a
        // register where the separate ops store and reload it as FP32: every `SFPMAD` result is
        // flushed, so that store changes no bit (as `SILU`'s fused product).
        p.load(LReg::L0, Format::Fp32, o);
        p.load(LReg::L1, Format::Fp32, tap(0));
        p.mul(LReg::L0, LReg::L1, LReg::L2);
        for j in 1..kernel {
            p.load(LReg::L0, Format::Fp32, 64 * j as u32 + o);
            p.load(LReg::L1, Format::Fp32, tap(j));
            p.mul(LReg::L0, LReg::L1, LReg::L3);
            p.add(LReg::L2, LReg::L3, LReg::L2);
        }
        if residual {
            // `ADD(out, x)`: `x` is the unshifted operand, the last tap's.
            p.load(LReg::L0, Format::Fp32, 64 * (kernel as u32 - 1) + o);
            p.add(LReg::L2, LReg::L0, LReg::L2);
        }
        // Row group `o` of slot 0 (or 2) is read above and by no other group: the sum may
        // overwrite it.
        p.store(LReg::L2, Format::Fp32, to + o);
    });
    let code = p.finish_code();
    match tail {
        Some(t) => code.then(t),
        None => code,
    }
}

/// The three roles of a job of `tiles` tiles, the first from the state where `carried`.
pub fn roles(
    layout: &Layout,
    g: &Geometry,
    epilogue: Epilogue,
    tiles: usize,
    carried: bool,
) -> ([Vec<Instruction>; 3], [Vec<Loop>; 3]) {
    assert!((1..=layout.run).contains(&tiles));
    let s = layout.sems;
    let stride = tile_base_units(TILE_SLOT);
    let past = g.past();
    let set = |p: &mut Vec<Instruction>, gpr: Gpr, v: u32| p.extend(set_gpr(gpr, v));

    // T0: the flat descriptor a slot wide, `Dst` rows 64 bytes apart for channel 1's `Y`; the
    // taps once; then a tile at a time, the pair's base a slot on.
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    unpack_config(&mut words, flat_descriptor(SLOT_DATUMS), layout.taps_at);
    emit::built(words.set_all(&[
        (unpack1::UNP0_ADDR_CTRL_XY_REG_1_Ystride, 64),
        (thcon::THCON_SEC0_REG5_Dest_cntx0_address, DST_BASE),
    ]));
    unpack.extend(config_program(&words));
    unpack.push(backend::wait_for_config(Before::UNPACKER));
    unpack.extend(clear_unpacker0_adcs());
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(
        &mut unpack,
        BASE_GPR,
        tile_base_units(layout.window_at) - stride,
    );
    for r in tap_runs(g.kernel) {
        unpack.extend(run_words(r));
    }
    let tile_block = |carried: bool| {
        let mut p = Vec::new();
        p.extend(sync::take(s.free, Before::UNPACKER));
        // The pair's base a slot on, once the unpacks from the last have read it
        // (`datapath::unpack_datums_to_dst_gpr`'s sequence).
        p.push(backend::wait_for_unpacker0(Before::CONFIG));
        p.push(backend::add_gprs(BASE_GPR, UNPACK_STRIDE_GPR, BASE_GPR));
        p.push(gpr_settled());
        p.push(backend::write_word(
            BASE_GPR,
            constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
        ));
        p.push(backend::wait_for_config(Before::UNPACKER));
        for j in 0..g.kernel {
            for r in runs(g.shift(j), past, carried, 64 * j as u32) {
                p.extend(run_words(r));
            }
        }
        p.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
        p
    };
    let mut unpack_loops = Vec::new();
    let rest = if carried {
        unpack.extend(tile_block(true));
        tiles - 1
    } else {
        tiles
    };
    if rest > 0 {
        let start = unpack.len() as u32;
        unpack.extend(tile_block(false));
        unpack_loops.push(Loop {
            start,
            len: unpack.len() as u32 - start,
            count: rest as u32,
        });
    }
    // Other programs reuse this thread's counters: retire the last unpack and leave them zero.
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    unpack.extend(clear_unpacker0_adcs());

    // T1: a tile's sums and epilogue, repeated.
    let math = tile_math(g.kernel, epilogue);
    let mut m = vec![state_id()];
    let block = m.len() as u32;
    m.extend(sync::take(s.unpacked, Before::SFPU));
    let at = m.len() as u32;
    m.extend_from_slice(&math.ins);
    m.extend(sync::post_after(Unit::Sfpu, s.computed));
    let mut math_loops = vec![Loop {
        start: block,
        len: m.len() as u32 - block,
        count: tiles as u32,
    }];
    math_loops.extend(math.loops.iter().map(|l| Loop {
        start: l.start + at,
        ..*l
    }));

    // T2: each tile's result to the next output slot.
    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(
        &mut pack,
        OUT_GPR,
        pack_dest_units(layout.out_at + TILE_DATA) - stride,
    );
    let pack_block = pack.len() as u32;
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
    ));
    pack.extend(sync::post_after(Unit::Packer, s.free));
    let pack_loop = Loop {
        start: pack_block,
        len: pack.len() as u32 - pack_block,
        count: tiles as u32,
    };
    pack.push(backend::wait_for_packer(Before::EVERYTHING));

    let code = [unpack, m, pack];
    let loops = [unpack_loops, math_loops, vec![pack_loop]];
    for (c, l) in code.iter().zip(&loops) {
        crate::code::check(l, c.len() as u32).expect("a causal convolution's loops fit");
    }
    (code, loops)
}

/// What decides a run's programs ([`roles`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RunKey {
    taps_at: u64,
    window_at: u64,
    out_at: u64,
    sems: SfpuSemaphores,
    kernel: usize,
    dilation: usize,
    /// The epilogue, a residual's divisor apart.
    epilogue: std::mem::Discriminant<Epilogue>,
    divisor: Option<Scalar>,
    tiles: usize,
    carried: bool,
}

/// [`roles`] as a kernel's programs.
fn run_programs(
    layout: &Layout,
    g: &Geometry,
    epilogue: Epilogue,
    tiles: usize,
    carried: bool,
) -> Programs {
    static KEPT: KeptPrograms<RunKey, Programs> = KeptPrograms::new("causal convolution programs");
    let key = RunKey {
        taps_at: layout.taps_at,
        window_at: layout.window_at,
        out_at: layout.out_at,
        sems: layout.sems,
        kernel: g.kernel,
        dilation: g.dilation,
        epilogue: std::mem::discriminant(&epilogue),
        divisor: match epilogue {
            Epilogue::Residual(by) => Some(by.into()),
            Epilogue::None | Epilogue::Silu => None,
        },
        tiles,
        carried,
    };
    KEPT.get_or_build(
        key,
        (layout, g, epilogue),
        |keep, k, (layout, g, epilogue)| {
            keep.programs(roles(layout, g, epilogue, k.tiles, k.carried))
        },
    )
}

/// How many runs each tile column is cut into for `units` units: the fewest tiles on the
/// busiest unit, each run also reading its previous tile and its taps.
pub fn pieces(rt: usize, ct: usize, units: usize, max_run: usize) -> usize {
    let units = units.max(1);
    let min = rt.div_ceil(max_run.max(1)).max(1);
    (min..=rt.max(1))
        .min_by_key(|&p| ((ct * p).div_ceil(units) * (rt.div_ceil(p) + 2), p))
        .unwrap_or(1)
}

/// A causal convolution: `y` (`[t, c]`) from `x` (`[t, c]`, or the column window `x_cols` of a wider
/// `x`) after `state` (`[past, c]`) with `taps` (`[k, c]`) at `dilation`, then `epilogue`.
#[derive(Clone, Copy)]
pub struct Conv<'a> {
    pub x: &'a DramTensor,
    pub x_cols: Option<Cols>,
    pub state: &'a DramTensor,
    pub taps: &'a DramTensor,
    pub dilation: usize,
    pub epilogue: Epilogue,
}

/// The op's work for `units` units.
pub fn build(alloc: &mut DramAlloc, conv: &Conv<'_>, units: usize) -> Result<Work> {
    let &Conv {
        x,
        x_cols,
        state,
        taps,
        dilation,
        epilogue,
    } = conv;
    let (x0, cols) = Cols::of(x_cols, x)?;
    let g = geometry(x, cols, state, taps, dilation)?;
    let rt = g.t.div_ceil(32);
    let ct = g.c.div_ceil(32);
    // `x`'s own tile columns: its reference names tile `(i, j)` as `first + i xct + j`, so the
    // window's column `j` is `x`'s `x0 + j`.
    let xct = x.grid()[1];
    let p = pieces(rt, ct, units, max_run());
    let run = rt.div_ceil(p);
    let layout = plan_layout(run)?;
    let out = DramTensor::alloc_elem(alloc, g.t, g.c, Elem::F32)?;
    out.set_pad(ConvPadding.produces(&[x]));
    let (rx, rs, rw, ro) = (
        x.tensor_ref().encode(),
        state.tensor_ref().encode(),
        taps.tensor_ref().encode(),
        out.tensor_ref().encode(),
    );
    let mut programs = std::collections::BTreeMap::new();
    let mut jobs = Vec::new();
    for j in 0..ct {
        let mut a = 0;
        while a < rt {
            let len = run.min(rt - a);
            let carried = a == 0;
            let programs = programs
                .entry((len, carried))
                .or_insert_with(|| run_programs(&layout, &g, epilogue, len, carried))
                .clone();
            let read = |first: usize,
                        count: usize,
                        at: u64,
                        flags: record::ReadRunFlags,
                        r: [[u32; 8]; 2]| {
                let (grid_ct, grid_rt) = match flags.contains(record::ReadRunFlags::COLUMN_MAJOR) {
                    false => (ct, 0),
                    true => (xct, rt),
                };
                [
                    record::ReadRun {
                        first: first as u32,
                        count: count as u32,
                        at: at as u32,
                        flags,
                        ct: grid_ct as u32,
                        rt: grid_rt as u32,
                    }
                    .encode(),
                    r[0],
                    r[1],
                ]
            };
            // Down the column: tile `n` of the run is `((first + n) % rt,
            // (first + n) / rt)`.
            let mut gather = Vec::new();
            gather.extend(read(
                j,
                1,
                layout.taps_at,
                record::ReadRunFlags::empty(),
                rw,
            ));
            if carried {
                gather.extend(read(
                    j,
                    1,
                    layout.window_at,
                    record::ReadRunFlags::empty(),
                    rs,
                ));
                gather.extend(read(
                    (x0 + j) * rt,
                    len,
                    layout.window_at + TILE_SLOT,
                    record::ReadRunFlags::COLUMN_MAJOR,
                    rx,
                ));
            } else {
                gather.extend(read(
                    (x0 + j) * rt + a - 1,
                    len + 1,
                    layout.window_at,
                    record::ReadRunFlags::COLUMN_MAJOR,
                    rx,
                ));
            }
            let mut scatter = Vec::new();
            for n in 0..len {
                scatter.push(
                    record::WriteRun {
                        first: ((a + n) * ct + j) as u32,
                        count: 1,
                        at: (layout.out_at + n as u64 * TILE_SLOT) as u32,
                        ct: 0,
                    }
                    .encode(),
                );
                scatter.extend(ro);
            }
            jobs.push(vec![
                Step::List {
                    what: "causal conv gather",
                    entries: gather,
                },
                Step::kernel(programs, layout.init.clone(), None),
                Step::List {
                    what: "causal conv scatter",
                    entries: scatter,
                },
            ]);
            a += len;
        }
    }
    let desc = crate::graph::OpDesc::new("causal conv", [x, state, taps], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Most rows a [`build_carry`] state carries: its index tile holds the pick rows and, below them,
/// the two rows of `SELECT_ROWS` indices.
pub const MAX_CARRY: usize = 30;
/// Most tile columns a [`build_carry`] batch stages from each source.
const CARRY_TILES: usize = 8;
/// Most batches a [`build_carry`] job runs.
const CARRY_BATCHES: usize = 64;

/// The index tile of [`build_carry`] for `rows`, the window positions (`[state, x]`'s rows,
/// ascending) the next state takes: `[past + 2, 32]` I32. Rows `0..past` are the merge's picks,
/// `c + 32` where row `p` comes from `x` (`rows[p] >= past`) and `c` where it comes from the state;
/// row `past` holds `x`'s rows, `rows[p] - past` clamped at 0, and row `past + 1` the state's,
/// `rows[p]` clamped at `past - 1` (each a valid row whichever source the merge keeps). A caller
/// on the card makes it with its own ops once a chunk; this is the host's, for gates.
pub fn carry_index(rows: &[i64]) -> Vec<i32> {
    let past = rows.len();
    let mut out = vec![0i32; (past + 2) * 32];
    for (p, &r) in rows.iter().enumerate() {
        let from_x = r >= past as i64;
        for c in 0..32 {
            out[p * 32 + c] = c as i32 + if from_x { 32 } else { 0 };
        }
        out[past * 32 + p] = (r - past as i64).max(0) as i32;
        out[(past + 1) * 32 + p] = r.min(past as i64 - 1) as i32;
    }
    out
}

/// The next state of a padded chunk's short convolution, as one op: the rows of the window
/// `[state, x]` (never built) that `index` ([`carry_index`]) names, `[past, c]` from `state`
/// (`[past, c]`) and `x` (`[t, c]`, or the column window `x_cols` of a wider `x`). Bit for bit
/// `[state, x].select(rows)`, or the composition `x.select(..)`, `state.select(..)` and a
/// `mask_where` between them: every datum moved, none computed. B alone: a batch a group of tile
/// columns reads the index tile, selects `x`'s rows into staged tiles by its row `past`
/// (`SELECT_ROWS`, from `x`'s own reference at the window's tile column) and the state's into
/// others by its row `past + 1`, then one `INDEX_PICK` a tile column copies the state's datums
/// over the rows that come from the state (the picks `c` land in the state's tile, the picks
/// `c + 32` are past it and copy nothing), and NC writes the merged tiles. An index outside its
/// table stops the mover before any read. The output's padding is undefined.
pub fn build_carry(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    x_cols: Option<Cols>,
    state: &DramTensor,
    index: &DramTensor,
    units: usize,
) -> Result<Work> {
    let (x0, c) = Cols::of(x_cols, x)?;
    for (what, t) in [("input", x), ("state", state)] {
        t.expect(&format!("a convolution carry's {what}"), Elem::F32)?;
    }
    index.expect("a convolution carry's indices", Elem::I32)?;
    let past = state.rows;
    if past == 0
        || past > MAX_CARRY
        || state.cols != c
        || [index.rows, index.cols] != [past + 2, 32]
        || x.rows == 0
        || state.placement.layout() != crate::tensor::Layout::Interleaved
    {
        return Err(TensorError::Shape(format!(
            "a convolution carry of [{}, {c}] after a state [{past}, {}] needs 1..={MAX_CARRY} \
             state rows of the input's width and [{}, 32] indices (got [{}, {}])",
            x.rows,
            state.cols,
            past + 2,
            index.rows,
            index.cols
        )));
    }
    let ct = c.div_ceil(32);
    let width = ct.div_ceil(units.max(1)).clamp(1, CARRY_TILES);
    let groups = ct.div_ceil(width);
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    let idx = req.scratch("carry index tile", TILE_SLOT, align, 0..1);
    let staged = req.scratch(
        "carry staged tiles",
        2 * 2 * CARRY_TILES as u64 * TILE_SLOT,
        align,
        0..1,
    );
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (idx, staged) = (layout.addr(idx), layout.addr(staged));
    // The mover does not check `SELECT_ROWS`'s slots against the data arena: this does.
    if !tt_isa::l1::DATA.contains(idx, TILE_SLOT)
        || !tt_isa::l1::DATA.contains(staged, 4 * CARRY_TILES as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "the carry's slots are outside the data arena".into(),
        ));
    }
    let out = DramTensor::alloc_elem(alloc, past, c, Elem::F32)?;
    out.set_pad(Pad::Undefined);
    // Row `q` of the index slot, read as a `[1, n]` tile's row 0.
    let row = |q: usize| idx + ((q / 16 * 512 + q % 16 * 16) * 4) as u64;
    let (rx, rs) = (x.tensor_ref().encode(), state.tensor_ref().encode());
    let index_tile = index.tile(0, 0);
    let batch = |b: usize, g: usize| {
        let j0 = g * width;
        let w = width.min(ct - j0);
        // This batch's `x` tiles, then the state's, the other half of the staging every batch.
        let xs = staged + (b % 2 * 2 * CARRY_TILES) as u64 * TILE_SLOT;
        let ss = xs + CARRY_TILES as u64 * TILE_SLOT;
        let mut read = vec![words::Move {
            op: words::MoveOp::Read,
            channel: u32::from(index_tile.channel().index()),
            port: 0,
            offset: index_tile.offset() as u32,
            l1: idx as u32,
            len: index_tile.len() as u32,
        }
        .encode()];
        for (at, bound, first, to, r) in [
            (row(past), x.rows, x0 + j0, xs, rx),
            (row(past + 1), past, j0, ss, rs),
        ] {
            read.push(
                record::SelectRows {
                    idx_at: at as u32,
                    count: past as u32,
                    bound: bound as u32,
                    j0: first as u32,
                    cols: w as u32,
                    stage_at: to as u32,
                    word: record::SelectRowsWord::default(),
                }
                .encode(),
            );
            read.extend(r);
        }
        let write = (0..w)
            .map(|k| {
                let (xk, sk) = (xs + k as u64 * TILE_SLOT, ss + k as u64 * TILE_SLOT);
                read.push(
                    words::Pick {
                        indices: idx as u32,
                        source: sk as u32,
                        output: xk as u32,
                        bound: 64,
                        first: 0,
                        rows: past as u32,
                        shape: words::PickShape::new(4).with_columns(32).with_tiles(1),
                    }
                    .encode(),
                );
                let to = out.tile(0, j0 + k);
                words::Move {
                    op: words::MoveOp::Write,
                    channel: u32::from(to.channel().index()),
                    port: k as u32 % u32::from(tt_isa::dram::PORTS),
                    offset: (to.offset() + TILE_DATA) as u32,
                    l1: (xk + TILE_DATA) as u32,
                    len: 4096,
                }
                .encode()
            })
            .collect::<Vec<_>>();
        crate::tensor::TransferBatch { read, write }
    };
    let jobs = crate::tensor::runs(groups, units, CARRY_BATCHES)
        .into_iter()
        .map(|run| {
            vec![Step::Transfer {
                what: "conv carry",
                depth: 2,
                batches: run.enumerate().map(|(b, g)| batch(b, g)).collect(),
            }]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("conv carry", [x, state, index], [&out]);
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shift a kernel of up to four taps at dilation 1 or 3 takes fills each `Dst` row of
    /// the slot once, from the window row `s` before its output row, in the same face column, in
    /// at most eight runs; a state's rows lead the first tile row.
    #[test]
    fn runs_cover_each_row_once_from_the_row_s_before() {
        for (past, carried) in [(32, false), (3, true), (9, true), (32, true)] {
            for s in 0..=past {
                let rs = runs(s, past, carried, 64);
                assert!(rs.len() <= 8, "shift {s}: {} runs", rs.len());
                let mut seen = [0u32; 64];
                for r in &rs {
                    assert_eq!(r.count % 16, 0);
                    for k in 0..r.count / 16 {
                        let row = (r.dst_row - 64 + k) as usize;
                        let (f, i) = (row / 16, row % 16);
                        let out_r = f / 2 * 16 + i;
                        let datum = (r.first + 16 * k) as usize;
                        let (sf, si) = (datum / 256, datum % 256 / 16);
                        let src_r = sf / 2 * 16 + si;
                        let u = match (r.z, carried) {
                            (1, _) => 32 + src_r,
                            (0, true) => 32 - past + src_r,
                            _ => src_r,
                        };
                        assert_eq!(u + s, 32 + out_r, "shift {s} row {out_r}");
                        assert_eq!(sf % 2, f % 2, "face column");
                        seen[row] += 1;
                    }
                }
                assert!(seen.iter().all(|&n| n == 1), "shift {s}: {seen:?}");
            }
        }
    }

    #[test]
    fn a_job_reads_its_column_and_writes_each_tile() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let x = DramTensor::alloc_elem(&mut alloc, 1000, 70, Elem::F32).unwrap();
        let state = DramTensor::alloc_elem(&mut alloc, 9, 70, Elem::F32).unwrap();
        let taps = DramTensor::alloc_elem(&mut alloc, 4, 70, Elem::F32).unwrap();
        let conv = Conv {
            x: &x,
            x_cols: None,
            state: &state,
            taps: &taps,
            dilation: 3,
            epilogue: Epilogue::Silu,
        };
        let work = build(&mut alloc, &conv, 8).unwrap();
        let (rt, ct) = (32, 3);
        let mut written = vec![0; rt * ct];
        for job in &work.jobs {
            let Step::List { entries, .. } = &job[2] else {
                panic!("scatter")
            };
            for e in entries.chunks_exact(3) {
                assert_eq!(e[0][0], record::WRITE_RUN);
                written[e[0][1] as usize] += 1;
            }
            let Step::Kernel { programs, .. } = &job[1] else {
                panic!("kernel")
            };
            for (roles, loops) in programs.roles().iter().zip(programs.loops()) {
                crate::code::check(loops, roles.len() as u32).unwrap();
            }
        }
        assert!(written.iter().all(|&n| n == 1));
        let short = Conv {
            state: &taps,
            epilogue: Epilogue::None,
            ..conv
        };
        assert!(build(&mut alloc, &short, 8).is_err());
    }

    /// The carry's index tile: the picks `c + 32` for a row from `x`, `c` for one from the state,
    /// then `x`'s rows and the state's, each clamped into its table.
    #[test]
    fn the_carry_index_names_each_rows_source() {
        let i = carry_index(&[1, 2, 3]);
        assert_eq!(i.len(), 5 * 32);
        assert_eq!((i[0], i[31], i[64], i[64 + 31]), (0, 31, 32, 63));
        assert_eq!(&i[96..99], &[0, 0, 0]);
        assert_eq!(&i[128..131], &[1, 2, 2]);
    }

    /// A carry's jobs write each output tile once, read `x` from its window's tile column, and
    /// refuse a window off a tile column and indices of the wrong shape.
    #[test]
    fn a_carry_writes_each_tile_once_from_its_window() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let x = DramTensor::alloc_elem(&mut alloc, 1024, 12352, Elem::F32).unwrap();
        let state = DramTensor::alloc_elem(&mut alloc, 3, 8192, Elem::F32).unwrap();
        let index = DramTensor::alloc_elem(&mut alloc, 5, 32, Elem::I32).unwrap();
        let cols = Some(Cols {
            first: 4096,
            cols: 8192,
        });
        let work = build_carry(&mut alloc, &x, cols, &state, &index, 120).unwrap();
        let mut written = vec![0; 256];
        let mut first = Vec::new();
        for job in &work.jobs {
            let Step::Transfer { batches, .. } = &job[0] else {
                panic!("a transfer")
            };
            for b in batches {
                assert_eq!(b.read[1][0], record::SELECT_ROWS);
                first.push(b.read[1][4]);
                for w in &b.write {
                    let k = (0..256)
                        .find(|&k| {
                            work.out.tile(0, k).offset() as u32 + TILE_DATA as u32 == w[3]
                                && u32::from(work.out.tile(0, k).channel().index()) == w[1]
                        })
                        .expect("an output tile");
                    written[k] += 1;
                }
            }
        }
        assert!(written.iter().all(|&n| n == 1), "{written:?}");
        assert_eq!(
            *first.iter().min().unwrap(),
            4096 / 32,
            "x's window's first tile column"
        );
        let off = Some(Cols {
            first: 4112,
            cols: 8192,
        });
        assert!(build_carry(&mut alloc, &x, off, &state, &index, 120).is_err());
        assert!(build_carry(&mut alloc, &x, cols, &state, &state, 120).is_err());
    }

    /// The math role's per-tile block fits a loop entry with the longest epilogue.
    #[test]
    fn a_tile_fits_one_loop_block() {
        for e in [Epilogue::None, Epilogue::Silu, Epilogue::Residual(3.0)] {
            let code = tile_math(MAX_KERNEL, e);
            assert!(
                code.ins.len() < 4000,
                "{e:?}: {} instructions",
                code.ins.len()
            );
        }
    }
}
