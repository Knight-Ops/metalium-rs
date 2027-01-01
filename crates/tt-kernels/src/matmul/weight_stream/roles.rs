//! The three role programs of one chunk of a streamed product.

use super::{ROWS, WIDTH};
use crate::code::{Code, Loop, Programs};
use crate::datapath::{config_program, pack_dest_units, tile_base_units as units};
use crate::emit;
use crate::loops::Item;
use crate::matmul::items::{finish_output, out_format, out_tile};
use crate::matmul::pair_order::{pair_code, PairCode, TilesPair};
use crate::matmul::subblocked::{math_offset, pack_row_word, PACK_ROW};
use crate::matmul::{
    math_prelude, Fidelity, LiveRows, MatmulSemaphores, Out, PriorLoad, ReloadSemaphores, Slots,
    SrcFormats, SrcRoute, TILE_DST_ROWS,
};
use crate::memo::KeptPrograms;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::{alu, thcon};
use tt_isa::constant;
use tt_isa::dm::TILE_SLOT;
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::l1::SLOT_BYTES;
use tt_isa::sync::{self, Unit};

/// Unpack role: each strip row's `A` tile, each column's `B` tile (bases), and their `K` steps.
const A_GPR: [Gpr; ROWS] = [Gpr::R28, Gpr::R29];
const B_GPR: [Gpr; WIDTH] = [Gpr::R30, Gpr::R31, Gpr::R32, Gpr::R33];
const A_STEP: Gpr = Gpr::R34;
const B_STEP: Gpr = Gpr::R35;
const PARTIAL: Gpr = Gpr::R36;
const SLOT: Gpr = Gpr::R37;
/// Pack role.
const OUT: Gpr = Gpr::R28;
const OUT_STEP: Gpr = Gpr::R29;
const DST: Gpr = Gpr::R30;

/// What a subblock's sums start from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Start {
    Zero,
    /// The partial at this address.
    Partial(u32),
}

/// One chunk of a subblock, as its programs need it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ChunkCode {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) count: usize,
    /// The chunk's `A` tile `(0, 0)`: row-major, `laid` tiles a row.
    pub(super) a_at: u32,
    pub(super) b_at: u32,
    /// The `K` tiles the chunk's operands are laid with: `count`, unless [`Probe::cut`](super::Probe::cut).
    pub(super) laid: usize,
    /// `B`'s tiles in the chunk by column (`laid` a column), else by row.
    pub(super) b_by_column: bool,
    /// The roles' setup written: not where [`Probe::no_setup`](super::Probe::no_setup) leaves the last kernel's.
    pub(super) setup: bool,
    /// The subblock's first chunk: what `Dst` starts from.
    pub(super) first: Option<Start>,
    /// Its last: packed as this at this address.
    pub(super) last: Option<(Out, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Sems {
    pub(super) pack: MatmulSemaphores,
    pub(super) reload: ReloadSemaphores,
    /// Posted by the unpack role's thread when it has read a chunk ([`tt_isa::dataflow::overlap`]).
    pub(super) done: sync::Semaphore,
}

/// `Dst`'s first row of a subblock's tile `(r, t)`.
fn row_of(r: usize, t: usize) -> u32 {
    ((r * WIDTH + t) as u32) * TILE_DST_ROWS
}

/// The columns of a strip row in the order a `K` step takes them: there, then back.
pub(super) fn columns(r: usize, cols: usize) -> Vec<usize> {
    if r % 2 == 0 {
        (0..cols).collect()
    } else {
        (0..cols).rev().collect()
    }
}

/// `step` `times` over, its own loops lowered: a step written out first (which records what it
/// replays) and the rest one loop of the runner's.
fn repeated(code: &mut Code, step: Vec<Item>, times: usize) {
    let words = |n: usize| {
        let items: Vec<Item> = (0..n).flat_map(|_| step.iter().cloned()).collect();
        crate::loops::lower_with(&items, false).words
    };
    let one = words(1);
    if times <= 2 {
        code.ins.extend(words(times));
        return;
    }
    let two = words(2);
    let rest = two
        .strip_prefix(&one[..])
        .expect("a step's own words first");
    code.ins.extend(&one);
    let start = code.ins.len() as u32;
    code.ins.extend(rest);
    code.loops.push(Loop {
        start,
        len: rest.len() as u32,
        count: times as u32 - 1,
    });
}

/// The three role programs of chunk `c`.
pub(super) fn chunk_roles(
    c: &ChunkCode,
    sems: &Sems,
    route: SrcRoute,
    fidelity: Fidelity,
) -> crate::code::LoopedRoles {
    let fmts = route.src_formats();
    let pair = pair_code((c.a_at, c.b_at), fmts, fidelity, false, LIVE);
    let kernel = Chunk {
        c,
        sems,
        slots: route.slots(),
        fmts,
        tiles: pair.tiles(),
        pair,
    };
    let (unpack, math) = (kernel.unpack(), kernel.math());
    (
        [unpack.ins, math.ins, kernel.pack()],
        [unpack.loops, math.loops, Vec::new()],
    )
}

/// Every row of a result is computed.
const LIVE: LiveRows = LiveRows::All;

/// What the roles of a chunk are made of.
struct Chunk<'a> {
    c: &'a ChunkCode,
    sems: &'a Sems,
    slots: Slots,
    fmts: SrcFormats,
    pair: PairCode,
    tiles: TilesPair,
}

fn set(p: &mut Vec<Instruction>, gpr: Gpr, value: u32) {
    p.extend(emit::set_gpr(gpr, value));
}

impl Chunk<'_> {
    /// A role's setup, where this chunk writes it.
    fn setup(&self, words: Vec<Instruction>) -> Vec<Instruction> {
        if self.c.setup {
            words
        } else {
            Vec::new()
        }
    }

    /// The `Dst` rows of the subblock's tiles, row-major.
    fn dst_rows(&self) -> impl Iterator<Item = u32> + '_ {
        let cols = self.c.cols;
        (0..self.c.rows).flat_map(move |r| (0..cols).map(move |t| row_of(r, t)))
    }

    fn unpack(&self) -> Code {
        let c = self.c;
        let mut code = Code::plain(self.setup(self.pair.prelude.clone()));
        let p = &mut code.ins;
        for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
            let row = c.a_at + (r * c.laid) as u32 * self.slots.a;
            set(p, gpr, self.fmts.a_base(row));
        }
        let (across, down) = if c.b_by_column {
            (c.laid, 1)
        } else {
            (1, c.cols)
        };
        for (t, &gpr) in B_GPR[..c.cols].iter().enumerate() {
            let column = c.b_at + (t * across) as u32 * self.slots.b;
            set(p, gpr, self.fmts.b_base(column));
        }
        set(p, A_STEP, units(self.slots.a));
        set(p, B_STEP, units(down as u32 * self.slots.b));
        if let Some(Start::Partial(partial)) = c.first {
            set(p, SLOT, units(TILE_SLOT));
            set(p, PARTIAL, units(partial) - units(TILE_SLOT));
            let priors = PriorLoad::new(&self.pair.words, &self.pair.adc, partial);
            p.extend(priors.tiles([PARTIAL, SLOT], self.dst_rows(), self.sems.reload));
        }
        let body = self.unpack_step().into_iter().map(Item::I).collect();
        let times = c.count as u32;
        p.extend(crate::loops::lower_with(&[Item::Repeat { times, body }], false).words);
        p.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        p.push(emit::wait_for_unpacker1(Before::EVERYTHING));
        code
    }

    /// One `K` step: each row's `A` tile, held while the columns' `B` tiles pass, there and back. The
    /// replay buffer holds its words, so that T0 pushes one a step: pushed word by word they take longer
    /// than the step's arithmetic at LoFi. A base is written while the unpack before it runs
    /// ([`moved_bases`](crate::matmul::retarget::moved_bases)).
    fn unpack_step(&self) -> Vec<Instruction> {
        let c = self.c;
        const SEC_A: ConfigWord = constant!(ConfigWord::of(thcon::THCON_SEC1_REG3_Base_address));
        const SEC_B: ConfigWord = constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address));
        let mut step = vec![crate::datapath::gpr_settled()];
        for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
            // The turn's tile is still in `SrcA`.
            let mut tiles = columns(r, c.cols).into_iter().skip(usize::from(r > 0));
            let first = tiles.next();
            step.push(emit::write_word(gpr, SEC_A));
            step.extend(first.map(|t| emit::write_word(B_GPR[t], SEC_B)));
            step.extend([tt_isa::sfpu::nop(), self.tiles.unpack_a]);
            step.extend(first.map(|_| self.tiles.unpack_b));
            for t in tiles {
                step.extend([
                    emit::write_word(B_GPR[t], SEC_B),
                    tt_isa::sfpu::nop(),
                    self.tiles.unpack_b,
                ]);
            }
        }
        for &gpr in B_GPR[..c.cols].iter().rev() {
            step.push(emit::add_gprs(gpr, B_STEP, gpr));
        }
        for &gpr in &A_GPR[..c.rows] {
            step.push(emit::add_gprs(gpr, A_STEP, gpr));
        }
        assert!(step.len() <= tt_isa::frontend::REPLAY_BUFFER as usize);
        step
    }

    fn math(&self) -> Code {
        let c = self.c;
        let mut setup = math_prelude();
        // The prelude's last word clears `Dst`, which here holds the subblock from its first chunk to
        // its last.
        let clear = setup.pop().expect("the clear");
        assert_eq!(clear, crate::datapath::CLEAR_DST);
        setup.extend(&self.pair.math_mods);
        let mut code = Code::plain(self.setup(setup));
        if let Some(start) = c.first {
            code.ins
                .extend(sync::take(self.sems.pack.free, Before::MATRIX));
            code.ins.push(clear);
            if let Start::Partial(_) = start {
                let reload = self.sems.reload;
                code.ins
                    .extend(sync::post_after(Unit::Matrix, reload.cleared));
                code.ins.extend(sync::take(reload.loaded, Before::MATRIX));
            }
        }
        repeated(&mut code, self.math_step(), c.count);
        code.ins.push(emit::wait_for_matrix(Before::EVERYTHING));
        code.ins.push(math_offset(0));
        let Some((out, _)) = c.last else {
            return code;
        };
        let rows: Vec<u32> = self.dst_rows().collect();
        let end = finish_output(out, &rows, LIVE, self.sems.pack.ready);
        code.then(Code::plain(crate::loops::lower_with(&end, false).words))
    }

    /// One `K` step's pairs, each handing back the tile that the next does not take.
    fn math_step(&self) -> Vec<Item> {
        let (rows, cols) = (self.c.rows, self.c.cols);
        let mut step = Vec::new();
        for r in 0..rows {
            for (n, t) in columns(r, cols).into_iter().enumerate() {
                step.push(Item::I(math_offset(row_of(r, t))));
                step.push(Item::I(self.tiles.reset));
                step.push(self.tiles.unit.clone());
                step.push(Item::I(match (n + 1 == cols, r + 1 == rows) {
                    (false, _) => self.tiles.release_b,
                    (true, false) => self.tiles.release_a,
                    (true, true) => self.tiles.release_both,
                }));
            }
        }
        step
    }

    fn pack(&self) -> Vec<Instruction> {
        let mut pack = match self.c.last {
            Some((out, at)) => self.pack_tiles(out, at + out_tile(out).l1_data()),
            None => Vec::new(),
        };
        pack.push(emit::wait_for_packer(Before::EVERYTHING));
        pack
    }

    /// The subblock packed as `out`, its first tile's datums at `first`.
    fn pack_tiles(&self, out: Out, first: u32) -> Vec<Instruction> {
        let words = pack_words(out, first);
        let mut p = config_program(&words);
        let tile = pack_dest_units(first + SLOT_BYTES) - pack_dest_units(first);
        set(&mut p, OUT_STEP, tile);
        set(&mut p, OUT, pack_dest_units(first));
        p.extend(sync::take(self.sems.pack.ready, Before::PACKER));
        let mut tiles = Vec::new();
        for row in self.dst_rows() {
            let mut head = vec![emit::wait_for_packer(Before::CONFIG)];
            set(&mut head, DST, pack_row_word(&words, row));
            head.extend([
                crate::datapath::gpr_settled(),
                emit::write_word(
                    OUT,
                    constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
                ),
                emit::write_word(DST, constant!(ConfigWord::of(PACK_ROW))),
                tt_isa::sfpu::nop(),
                emit::wait_for_config(Before::PACKER),
                emit::add_gprs(OUT, OUT_STEP, OUT),
            ]);
            tiles.extend(head.into_iter().map(Item::I));
            tiles.extend(crate::datapath::pack_rows_items(TILE_DST_ROWS));
        }
        p.extend(crate::loops::lower_with(&tiles, false).words);
        p.extend(sync::post_after(Unit::Packer, self.sems.pack.free));
        // Later packs read `Dst` from row 0.
        p.push(emit::wait_for_packer(Before::CONFIG));
        set(&mut p, DST, pack_row_word(&words, 0));
        p.push(crate::datapath::gpr_settled());
        p.push(emit::write_word(DST, constant!(ConfigWord::of(PACK_ROW))));
        p
    }
}

/// What sets the configuration words a chunk's unpack and pack roles share with the Matrix Unit: the
/// operands' formats, and nothing of the chunk or its result
/// (`what_the_roles_write_of_shared_words_agrees`).
fn family(fmts: SrcFormats) -> u16 {
    let code = |format: tt_isa::tile::L1Format| {
        let code = format.code();
        code.expect("the format of an operand that is unpacked") as u16
    };
    code(fmts.a) | (fmts.a_out as u16) << 4 | code(fmts.b) << 8 | (fmts.b_out as u16) << 12
}

/// The pack role's configuration for a subblock packed as `out`, its first tile's datums at `first`.
fn pack_words(out: Out, first: u32) -> ConfigWords {
    let mut words = ConfigWords::new();
    crate::datapath::pack_config(&mut words, first);
    emit::built(words.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out)));
    if out == Out::Bfp8 {
        // As `bfp::compress` packs a tile.
        let exponents = TileFormat::BFP8.image().exponent_section_bytes();
        emit::built(words.set_all(&[
            (
                thcon::THCON_SEC0_REG1_Exp_section_size,
                exponents as u32 / 16,
            ),
            (alu::ALU_ROUNDING_MODE_Packer_srnd_en, 0),
        ]));
    }
    words
}

/// [`chunk_roles`] as a kernel's programs, or, with no chunk, a kernel of none ([`Probe::empty`]).
///
/// [`Probe::empty`]: super::Probe::empty
pub(super) fn chunk_programs(
    chunk: Option<ChunkCode>,
    sems: Sems,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Programs {
    type Key = (Option<ChunkCode>, Sems, SrcRoute, Fidelity);
    static KEPT: KeptPrograms<Key, Programs> = KeptPrograms::new("weight-stream programs");
    KEPT.get_or_build((chunk, sems, route, fidelity), (), |keep, key, ()| {
        let (chunk, sems, route, fidelity) = key;
        match chunk {
            Some(code) => {
                let programs = keep.programs(chunk_roles(code, sems, *route, *fidelity));
                programs.overlapped(keep, sems.done, family(route.src_formats()))
            }
            None => keep.programs(Default::default()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chunk may start while the one before still runs, so while the Matrix Unit works and the packer
    /// packs, the unpack role writes its configuration again and the pack role its own: a word that both
    /// write has to be the same from either.
    #[test]
    fn what_the_roles_write_of_shared_words_agrees() {
        let formats = [TileFormat::FP32, TileFormat::BF16, TileFormat::BFP8];
        let mut families = std::collections::HashSet::new();
        let mut shared = 0;
        for (a, b) in formats
            .iter()
            .flat_map(|a| formats.iter().map(move |b| (*a, *b)))
        {
            let Some(route) = SrcRoute::edges(a, b) else {
                continue;
            };
            let fmts = route.src_formats();
            assert!(families.insert(family(fmts)), "{a:?} {b:?}");
            let pair = pair_code((0x10_0000, 0x12_0000), fmts, Fidelity::HiFi2, false, LIVE);
            for out in [Out::Fp32, Out::Bf16, Out::Bfp8] {
                for &(at, value) in pack_words(out, 0x14_0010).words() {
                    let other = pair.words.words().iter().find(|w| w.0 == at);
                    if let Some(&(_, unpack)) = other {
                        assert_eq!(unpack, value, "word {at} for {a:?} by {b:?} as {out:?}");
                        shared += 1;
                    }
                }
            }
        }
        assert!(shared > 0, "the roles share no word: nothing was compared");
    }
}
