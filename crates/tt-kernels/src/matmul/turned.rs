//! A transposed `A` transposed in L1 by the product's own kernel (`docs/guide/matmul.md`).
//!
//! `A` goes to `SrcB`, whose unpacker cannot transpose. The gather reads `A`'s tiles as they lie,
//! each into the slot its transpose belongs in, and the kernel starts by turning them there: a tile
//! whole into `SrcA` through the unpacker's own transpose (`Haloize_mode`, within each face), moved to
//! `Dst` with faces 1 and 2 exchanged, and packed back to its slot. The product behind it is the one
//! that reads an untransposed `A`, word for word.

use super::pair_order::whole_tile;
use super::{tile_descriptor, TILE_DST_ROWS};
use crate::choice::Choice;
use crate::code::{looped, Code, Loop, LoopedRoles, Programs};
use crate::datapath::{config_program, gpr_settled, pack_dest_units, tile_base_units, Unpacker};
use crate::emit;
use crate::memo::KeptPrograms;
use crate::runtime::SemaphoreInit;
use tt_isa::backend::{Before, ConfigWord, ConfigWords, Gpr};
use tt_isa::cfg::generated::{alu, thcon};
use tt_isa::constant;
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::generated::typed;
use tt_isa::isa::{Bits, Instruction};
use tt_isa::l1::SLOT_DATA;
use tt_isa::mailbox;
use tt_isa::matrix::Banks;
use tt_isa::sync::{self, Semaphore, Unit};
use tt_isa::tile::L1Format;

/// The address each role steps, and a slot. The product behind sets its own.
const AT_GPR: Gpr = Gpr::R24;
const SLOT_GPR: Gpr = Gpr::R28;

/// The pack role's word to the unpack role that every tile is back in its slot.
const TURNED: &str = "matmul A turned";

/// Declare what [`turned`] needs beside the product's own.
pub(crate) fn declare(req: &mut crate::l1::Requirements) {
    req.semaphore(TURNED, 0, 0..1);
}

/// `tiles` slots from `at`, turned before a product that runs on `init`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Turn {
    at: u32,
    tiles: usize,
    sems: super::MatmulSemaphores,
    turned: Semaphore,
    /// How many of `sems.free` are all of `Dst`: what the product starts it at.
    sections: u8,
}

impl Turn {
    /// The `tiles` of `A` from `at`, of a product of `sems` placed at `l1` whose run starts as `init`.
    pub(crate) fn new(
        at: u32,
        tiles: usize,
        sems: super::MatmulSemaphores,
        init: &[SemaphoreInit],
        l1: &crate::l1::Placed,
    ) -> Self {
        let free = init.iter().find(|&&(s, ..)| s == sems.free);
        let &(_, sections, _) = free.expect("the run initialises its free semaphore");
        Turn {
            at,
            tiles,
            sems,
            turned: l1.semaphore(TURNED),
            sections,
        }
    }
}

static TURN_A: Choice<bool> = Choice::unset(&[false, true]);

/// Whether a product's transposed FP32 `A` is transposed by its kernel (the default), process-wide.
/// Off, the mover transposes each tile as it reads it (`READ_TRANSPOSED`, ~10 us a tile on silicon),
/// to the same product.
pub fn set_turn_a(on: bool) {
    TURN_A.set(on);
}

/// [`set_turn_a`]'s.
pub(crate) fn turns_a() -> bool {
    #[cfg(test)]
    if let Some(on) = TURN_HERE.get() {
        return on;
    }
    TURN_A.get_or_set(|| true)
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`set_turn_a`], on its own thread (`crate::choice::own`).
    pub(crate) static TURN_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A negative control only (`step499_kernel_transposed_a`): faces 1 and 2 stay where they are, so each
/// tile is transposed within its faces alone and the product is **wrong**. Process-wide.
static KEEP_FACES: crate::probe::Switch = crate::probe::Switch::off();

#[doc(hidden)]
#[cfg(any(test, feature = "test-probes"))]
pub fn probe_turn_keeps_faces(on: bool) {
    KEEP_FACES.set(on);
}

/// `programs` behind a turn of its `A`, or `None` where a role then outgrows its slot, or the program
/// cache that `programs` itself fits.
pub(crate) fn turned(programs: &Programs, turn: Turn) -> Option<Programs> {
    /// The product's programs, by their identity, and whether the faces stay.
    type Key = (u64, Turn, bool);
    static KEPT: KeptPrograms<Key, Option<Programs>> = KeptPrograms::new("turned matmul programs");
    let key = (programs.id(), turn, KEEP_FACES.on());
    KEPT.get_or_build(key, programs, |keep, &(_, turn, keep_faces), programs| {
        let roles = before(programs, turn, keep_faces)?;
        Some(keep.programs(roles))
    })
}

fn before(programs: &Programs, turn: Turn, keep_faces: bool) -> Option<LoopedRoles> {
    let mut roles = [turn.unpack(), turn.math(keep_faces), turn.pack()];
    for (t, role) in roles.iter_mut().enumerate() {
        let product = programs.code(t);
        let cached = |code: &Code| {
            let words = code.stored().ok()?.0.len();
            let fits = words <= mailbox::PROGRAM_MAX as usize;
            Some((fits, crate::program_cache::admitted(words)))
        };
        let (_, was_cached) = cached(&product)?;
        role.append(&product);
        let (fits, is_cached) = cached(role)?;
        if !fits || (was_cached && !is_cached) {
            return None;
        }
    }
    looped(roles).ok()
}

/// `body` `times` over at the end of `code`: one loop, of several bodies a turn where `times` passes
/// what a loop counts.
fn repeat(code: &mut Code, times: usize, body: &[Instruction]) {
    let most = 1 << mailbox::loops::COUNT_BITS;
    let each = times.div_ceil(most).max(1);
    let (turns, left) = (times / each, times % each);
    let start = code.ins.len();
    code.ins.extend(body.repeat(each));
    if turns > 1 {
        code.loops.push(Loop::since(start, &code.ins, turns));
    }
    code.ins.extend(body.repeat(left));
}

impl Turn {
    /// Each tile whole into `SrcA`, its faces transposed; then the wait for them all to be back.
    fn unpack(&self) -> Code {
        let mut words = ConfigWords::new();
        emit::built(crate::datapath::unpack_src_transposed_config(
            &mut words,
            tile_descriptor(L1Format::Fp32),
            tt_isa::format::TileFormat::FP32.image_at(self.at.into()),
            super::TF32_CODE,
        ));
        emit::built(words.set_all(&[
            (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
            (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0),
        ]));
        let mut code = Code::plain(crate::datapath::src_thread_config());
        let p = &mut code.ins;
        p.extend(config_program(&words));
        p.extend(whole_tile(Unpacker::SrcA));
        let base = super::SrcFormats::same(L1Format::Fp32, super::TF32_CODE).b_base(self.at);
        p.extend(emit::set_gpr(AT_GPR, base));
        p.extend(emit::set_gpr(SLOT_GPR, tile_base_units(TILE_SLOT)));
        let (unpack, _) = Banks::after_reset().unpack_a(crate::datapath::UNPACK);
        // As [`moved_bases`](super::retarget::moved_bases): an unpack has taken its base once it is
        // past the Wait Gate.
        let body = [
            unpack,
            emit::add_gprs(AT_GPR, SLOT_GPR, AT_GPR),
            gpr_settled(),
            emit::write_word(
                AT_GPR,
                constant!(ConfigWord::of(thcon::THCON_SEC0_REG3_Base_address)),
            ),
            tt_isa::sfpu::nop(),
        ];
        repeat(&mut code, self.tiles, &body);
        code.ins.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        code.ins.extend(sync::take(self.turned, Before::EVERYTHING));
        code
    }

    /// Each tile from `SrcA` to the first rows of `Dst`, all of which it takes from the packer.
    fn math(&self, keep_faces: bool) -> Code {
        let all_free =
            || (0..self.sections).flat_map(|_| sync::take(self.sems.free, Before::MATRIX));
        let mut body: Vec<Instruction> = all_free().collect();
        let (_, mut banks) = Banks::after_reset().unpack_a(crate::datapath::UNPACK);
        let faces = if keep_faces {
            [0, 1, 2, 3]
        } else {
            [0, 2, 1, 3]
        };
        for (to, from) in faces.into_iter().enumerate() {
            for half in [0, 8] {
                let (moved, next) = banks.mova2d(typed::Mova2D {
                    move8_rows: Bits::ONE,
                    src_row: emit::src_row(from * 16 + half),
                    dst_row: emit::dst_row(to as u32 * 16 + half),
                    ..typed::Mova2D::ZERO
                });
                body.push(moved);
                banks = next;
            }
        }
        body.push(emit::wait_for_matrix(Before::EVERYTHING));
        body.push(banks.release_a().0);
        body.extend(sync::post_after(Unit::Matrix, self.sems.ready));
        let mut code = Code::plain(super::math_prelude());
        repeat(&mut code, self.tiles, &body);
        // The product clears `Dst` as it starts: not before the last tile is out of it.
        code.ins.extend(all_free());
        code.ins
            .extend((0..self.sections).map(|_| sync::post(self.sems.free)));
        code
    }

    /// Each tile back to its slot.
    fn pack(&self) -> Code {
        let first = self.at + SLOT_DATA;
        let slot = tile_base_units(TILE_SLOT);
        let mut words = ConfigWords::new();
        crate::datapath::pack_config(&mut words, first);
        let mut code = Code::plain(config_program(&words));
        code.ins.extend(emit::set_gpr(SLOT_GPR, slot));
        code.ins
            .extend(emit::set_gpr(AT_GPR, pack_dest_units(first) - slot));
        let mut body = vec![
            emit::wait_for_packer(Before::CONFIG),
            emit::add_gprs(AT_GPR, SLOT_GPR, AT_GPR),
            gpr_settled(),
            emit::write_word(
                AT_GPR,
                constant!(ConfigWord::of(thcon::THCON_SEC0_REG1_L1_Dest_addr)),
            ),
            tt_isa::sfpu::nop(),
            emit::wait_for_config(Before::PACKER),
        ];
        body.extend(sync::take(self.sems.ready, Before::PACKER));
        let rows = crate::datapath::pack_rows_items(TILE_DST_ROWS);
        body.extend(crate::loops::lower_with(&rows, false).words);
        body.push(emit::wait_for_packer(Before::EVERYTHING));
        body.extend((0..self.sections).map(|_| sync::post(self.sems.free)));
        repeat(&mut code, self.tiles, &body);
        code.ins.extend(sync::post_after(Unit::Packer, self.turned));
        code
    }
}
