//! `SrcA`/`SrcB` bank ownership, in the types.
//!
//! Each of `SrcA` and `SrcB` has two banks, and each bank is owned either by the
//! unpackers or by the Matrix Unit (`WormholeB0/.../SrcASrcB.md`). The unpacker
//! and the Matrix Unit each keep their *own* pointer to the bank they are using,
//! and the two pointers only move when an instruction says so: an `UNPACR` with
//! `FlipSrc` hands the unpacker's bank to the Matrix Unit and moves the unpacker
//! on (`UNPACR_Regular.md:762-771`); an `MVMUL` or `SETRWC` with `FlipSrcA`/`B`
//! hands the Matrix Unit's bank back and moves *it* on (`MVMUL.md`, `SETRWC.md`);
//! checked non-reset `CLEARDVALID` releases do the same (`CLEARDVALID.md`).
//! Clearing and shifting data do not move the pointers, and the hardware waits -- rather than faults -- on a
//! bank the wrong client owns.
//!
//! So the failure modes are not faults. They are a deadlock (waiting on a bank
//! nobody will hand over) or, worse, the two pointers drifting apart so that the
//! Matrix Unit reads a bank the unpacker is no longer writing. It takes no more
//! than an `UNPACR` with `FlipSrc`, then a `MOVA2D` (which does not flip), then a
//! second `UNPACR` -- which wrote bank 1 while the move read bank 0 again, and
//! returned the first run's data with no diagnostic
//! (`crates/tt-tests/tests/probe_src.rs`,
//! `a_corrupted_datum_moves_exactly_one_src_element`).
//!
//! # The discipline this enforces
//!
//! **Lockstep.** Every bank the unpacker hands over is handed back by exactly one
//! flipping consumer before the unpacker writes again. Under that discipline the
//! two pointers agree when empty, differ after unpacker handover, and agree
//! again after matrix release. Each operand is in one of three states:
//!
//! * [`Empty`] -- the unpacker owns the current bank and nothing is staged in it.
//! * [`Filling`] -- the unpacker has written some rows without handing the bank
//!   over (`UNPACR` with `FlipSrc` clear), and more are to come.
//! * [`Loaded`] -- the Matrix Unit owns the bank; any number of non-flipping
//!   consumers may read it (fidelity phases, several `SrcB` blocks against one
//!   `SrcA`), and a flipping one releases it back to [`Empty`].
//!
//! This is stricter than the hardware -- double-buffering, where the unpacker fills
//! bank 1 while the Matrix Unit reads bank 0, is legal -- but it is the discipline
//! in which a bank mix-up cannot be written, and relaxing it means adding states,
//! not removing checks.
//!
//! # `UnpackToDst` and `SrcA`
//!
//! `UnpackToDst` leaves `SrcA[Bank]` as `UnpredictableValue` (`UNPACR_Regular.md`),
//! where `Bank` is the unpacker's current bank. It waits for that bank to be the
//! unpackers' first, so it cannot clobber data the Matrix Unit holds -- but it
//! *does* destroy rows staged by a non-flipping `UNPACR` still waiting for the rest
//! of their operand. So [`Banks::unpack_to_dst`] requires `SrcA` to be [`Empty`],
//! which is what makes the two unpack modes mutually exclusive, as they must
//! be.
//!
//! # What is deliberately absent
//!
//! * `SETDVALID`: ttsim says its "interaction … with implied src format is
//!   ill-specified (use UNPACR_NOP instead)", and on Blackhole the implied format
//!   is how `MVMUL` learns what the bank holds. `FlipSrc` on the `UNPACR` itself is
//!   default handover; [`Banks::handover_a`] and [`Banks::handover_b`] explicitly
//!   publish retired partial unpacks with `UNPACR_NOP_SETDVALID`.
//! * `CLEARDVALID` with `Reset` set: "unsafe and drops SrcA/B banks"
//!   ([tt-metal#22383](https://github.com/tenstorrent/tt-metal/issues/22383)), as
//!   both ttsim and the hardware bug register say.
//!
//! Regular unpack instructions wait at the ownership gate. Explicit NOP
//! handover does not: its checked sequence drains C1/C2, then waits on C5/C6
//! (Blackhole conditions, not the Wormhole page's C10/C11).
//!
//! # Where the state starts
//!
//! [`Banks::after_reset`] asserts both operands [`Empty`], which is the documented
//! reset state (`AllowedClient = Unpackers`, every bank pointer 0). It is *not*
//! true after a program that ended with an operand [`Loaded`]: the state lives in
//! the coprocessor, not in the program, and outlives it.

pub mod debug;

use core::marker::PhantomData;

use crate::backend::{cond, Before};
use crate::isa::generated::typed;
use crate::isa::{Bits, Instruction};

/// Reset all four packer exponent histograms and their maximum-exponent state.
/// This is unrelated to selecting a block's shared BFP exponent. Drain pack
/// work before issuing it, then wait for the Matrix Unit before reading state.
pub const fn clear_exponent_history() -> Instruction {
    typed::clrexphist()
}

/// The unpacker owns the operand's current bank, and nothing is staged in it.
#[derive(Debug)]
pub struct Empty;
/// Rows have been unpacked without handing the bank over; more are to come.
#[derive(Debug)]
pub struct Filling;
/// The Matrix Unit owns the operand's current bank.
#[derive(Debug)]
pub struct Loaded;

/// The ownership state of `SrcA` (`A`) and `SrcB` (`B`) for one program's
/// instruction sequences. Zero-sized; moved through every instruction that changes it.
#[must_use = "the bank state is the only record of who owns each bank"]
#[derive(Debug)]
pub struct Banks<A, B> {
    _state: PhantomData<(A, B)>,
}

const fn banks<A, B>() -> Banks<A, B> {
    Banks {
        _state: PhantomData,
    }
}

impl Banks<Empty, Empty> {
    /// Both operands empty, as after a reset. See the module note: this is a
    /// claim about the coprocessor, which the caller makes.
    pub const fn after_reset() -> Self {
        banks()
    }
}

/// The operand that selects an unpacker.
const UNPACKER0: Bits<1> = Bits::ZERO;
const UNPACKER1: Bits<1> = Bits::ONE;

const fn unpacr(which: Bits<1>, flip: bool, base: typed::UnpacrRegular) -> Instruction {
    typed::UnpacrRegular {
        which_unpacker: which,
        flip_src: Bits::flag(flip),
        ..base
    }
    .encode()
}

const fn mvmul(flip_a: bool, flip_b: bool, base: typed::Mvmul) -> Instruction {
    typed::Mvmul {
        flip_src_a: Bits::flag(flip_a),
        flip_src_b: Bits::flag(flip_b),
        ..base
    }
    .encode()
}

const fn release(flip_a: bool, flip_b: bool) -> Instruction {
    typed::Setrwc {
        flip_src_a: Bits::flag(flip_a),
        flip_src_b: Bits::flag(flip_b),
        ..typed::Setrwc::ZERO
    }
    .encode()
}

/// Drain the unpacker, wait until its current bank is its own, then hand it over.
const fn handover_after(busy: Bits<13>, owner: Bits<13>, which: Bits<1>) -> [Instruction; 3] {
    let every = Before::EVERYTHING.operand();
    [
        typed::stallwait(every, busy),
        typed::stallwait(every, owner),
        typed::unpacr_nop_setdvalid(which),
    ]
}

/// A bank owned by an unpacker. Only `Empty` and `Filling` implement this
/// sealed bound; clearing discards any staged-data claim.
pub trait UnpackerOwned: private::Sealed {}
mod private {
    pub trait Sealed {}
    impl Sealed for super::Empty {}
    impl Sealed for super::Filling {}
}
impl UnpackerOwned for Empty {}
impl UnpackerOwned for Filling {}

/// How SHIFTXB fills lane 15 after moving lanes 1..15 to lanes 0..14.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ShiftBMode {
    Rotate,
    ZeroFill,
}

const fn zero_src(matrix: bool, a: bool, b: bool) -> Instruction {
    typed::Zerosrc {
        single_bank_matrix_unit: Bits::flag(matrix),
        clear_src_a: Bits::flag(a),
        clear_src_b: Bits::flag(b),
        ..typed::Zerosrc::ZERO
    }
    .encode()
}

impl<A: UnpackerOwned, B> Banks<A, B> {
    /// Zero unpacker 0's current bank, discarding staged rows. Drain unpacker
    /// work before issuing this Matrix Unit instruction; coordinate other
    /// issuing roles through semaphores. Neither bank pointer moves.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a(typed::UnpacrRegular::ZERO);
    /// let _ = b.zerosrc_unpacker_a();
    /// ```
    pub const fn zerosrc_unpacker_a(self) -> (Instruction, Banks<Empty, B>) {
        (zero_src(false, true, false), banks())
    }

    /// Sequenced clear on unpacker 0's current bank. WaitLikeUnpacr=1,
    /// BothBanks=0, clear value=0. Subsequent handover uses regular UNPACR.
    pub const fn unpacr_nop_zerosrc_a(self) -> (Instruction, Banks<Empty, B>) {
        (
            typed::unpacr_nop_zerosrc(UNPACKER0, Bits::ONE, Bits::ZERO, Bits::ZERO),
            banks(),
        )
    }
}
impl<A, B: UnpackerOwned> Banks<A, B> {
    /// Zero unpacker 1's current bank. Same scheduling contract as the A form.
    pub const fn zerosrc_unpacker_b(self) -> (Instruction, Banks<A, Empty>) {
        (zero_src(false, false, true), banks())
    }

    /// Sequenced current-bank zero on unpacker 1; staged rows are discarded.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b(typed::UnpacrRegular::ZERO);
    /// let _ = b.unpacr_nop_zerosrc_b();
    /// ```
    pub const fn unpacr_nop_zerosrc_b(self) -> (Instruction, Banks<A, Empty>) {
        (
            typed::unpacr_nop_zerosrc(UNPACKER1, Bits::ONE, Bits::ZERO, Bits::ZERO),
            banks(),
        )
    }
}
impl<A: UnpackerOwned, B: UnpackerOwned> Banks<A, B> {
    /// Clear both operands' current unpacker banks, not both physical banks.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b(typed::UnpacrRegular::ZERO);
    /// let _ = b.zerosrc_unpacker_both();
    /// ```
    pub const fn zerosrc_unpacker_both(self) -> (Instruction, Banks<Empty, Empty>) {
        (zero_src(false, true, true), banks())
    }
}
impl<B> Banks<Loaded, B> {
    /// Clear the current matrix-owned A bank without releasing it.
    pub const fn zerosrc_matrix_a(self) -> (Instruction, Self) {
        (zero_src(true, true, false), banks())
    }
    /// Release A and advance the matrix pointer. Reset and KeepReadingSameSrc
    /// are fixed to zero; this does not replace the SETRWC release helper.
    ///
    /// ```compile_fail
    /// use tt_isa::matrix::Banks;
    /// let _ = Banks::after_reset().cleardvalid_a();
    /// ```
    pub const fn cleardvalid_a(self) -> (Instruction, Banks<Empty, B>) {
        (
            typed::cleardvalid(Bits::ZERO, Bits::ONE, Bits::ZERO, Bits::ZERO),
            banks(),
        )
    }
}
impl<A> Banks<A, Loaded> {
    /// Clear the current matrix-owned B bank without releasing it.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b_partial(typed::UnpacrRegular::ZERO);
    /// let _ = b.zerosrc_matrix_b();
    /// ```
    pub const fn zerosrc_matrix_b(self) -> (Instruction, Self) {
        (zero_src(true, false, true), banks())
    }
    /// Release B and advance the matrix pointer, without reset or retained-bank reading.
    pub const fn cleardvalid_b(self) -> (Instruction, Banks<A, Empty>) {
        (
            typed::cleardvalid(Bits::ONE, Bits::ZERO, Bits::ZERO, Bits::ZERO),
            banks(),
        )
    }
    /// Shift one physical SrcB row without flipping. Hardware addresses
    /// `(src_row + RWC.SrcB) & 63`, then applies address modifier 0..7.
    ///
    /// ```compile_fail
    /// use tt_isa::isa::Bits;
    /// use tt_isa::matrix::{Banks, ShiftBMode};
    /// let _ = Banks::after_reset().shiftxb(Bits::ZERO, Bits::ZERO, ShiftBMode::Rotate);
    /// ```
    pub const fn shiftxb(
        self,
        src_row: Bits<6>,
        addr_mod: Bits<3>,
        mode: ShiftBMode,
    ) -> (Instruction, Self) {
        (
            typed::shiftxb(
                addr_mod,
                Bits::flag(matches!(mode, ShiftBMode::ZeroFill)),
                src_row,
            ),
            banks(),
        )
    }
}
impl Banks<Loaded, Loaded> {
    /// Clear both current matrix banks, preserving both ownership claims.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.unpack_b(typed::UnpacrRegular::ZERO);
    /// let _ = b.zerosrc_matrix_both();
    /// ```
    pub const fn zerosrc_matrix_both(self) -> (Instruction, Self) {
        (zero_src(true, true, true), banks())
    }
    /// Release and advance both matrix bank pointers.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a(typed::UnpacrRegular::ZERO);
    /// let _ = b.cleardvalid_both();
    /// ```
    pub const fn cleardvalid_both(self) -> (Instruction, Banks<Empty, Empty>) {
        (
            typed::cleardvalid(Bits::ONE, Bits::ONE, Bits::ZERO, Bits::ZERO),
            banks(),
        )
    }

    /// `SETRWC` with both flips: hand both back without consuming them again. For operands
    /// that stay loaded across many consumers whose words must not differ (a whole tile in each
    /// `Src`, read by a repeated block of `MVMUL`s): the release follows the block.
    pub const fn release_both(self) -> (Instruction, Banks<Empty, Empty>) {
        (release(true, true), banks())
    }
}

// --- Unpacker 0: `SrcA` --------------------------------------------------------

impl<B> Banks<Empty, B> {
    /// Unpack a whole `SrcA` operand and hand it to the Matrix Unit.
    ///
    /// `base` carries the ADC increments and context fields; `WhichUnpacker`,
    /// `FlipSrc` is set here.
    pub const fn unpack_a(self, base: typed::UnpacrRegular) -> (Instruction, Banks<Loaded, B>) {
        (unpacr(UNPACKER0, true, base), banks())
    }

    /// Unpack part of a `SrcA` operand, keeping the bank.
    pub const fn unpack_a_partial(
        self,
        base: typed::UnpacrRegular,
    ) -> (Instruction, Banks<Filling, B>) {
        (unpacr(UNPACKER0, false, base), banks())
    }

    /// `UnpackToDst` through unpacker 0. Leaves `SrcA`'s current bank
    /// unpredictable, which is harmless only because nothing is staged in it.
    ///
    /// The instruction is the same `UNPACR` as a `SrcA` unpack; what makes it a
    /// `Dst` unpack is configuration (`Unpack_if_sel_cntx`), which this cannot see.
    /// The type records the caller's intent.
    pub const fn unpack_to_dst(self, base: typed::UnpacrRegular) -> (Instruction, Banks<Empty, B>) {
        (unpacr(UNPACKER0, false, base), banks())
    }
}

impl<B> Banks<Filling, B> {
    /// The encoding is a measured one (`UNPACR_NOP_SETDVALID_BH`). `UNPACR_NOP.md`
    /// describes the form for Blackhole as it was measured, and calls it
    /// `UnsupportedFunctionality`; ttsim refuses it.
    ///
    /// Publish staged A without reading more datums. Drain unpacker 0, wait
    /// for current-bank ownership, then hand over and reset its source row.
    /// The caller must establish CFG_STATE_ID, SRCA_SET.Base and the unpacker's
    /// output format, and retire configuration writes before staging. `Banks`
    /// cannot inspect externally written configuration. Retire this sequence
    /// before publishing a semaphore to another issuing role.
    ///
    /// Uses the measured Blackhole non-clearing profile 0x1e9. The inherited
    /// Wormhole fixed mode 7 is a stream-pop on Blackhole and is not used here.
    ///
    /// ```compile_fail
    /// use tt_isa::matrix::Banks;
    /// let _ = Banks::after_reset().handover_a();
    /// ```
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.handover_a();
    /// let _ = b.handover_a();
    /// ```
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.zerosrc_unpacker_a();
    /// let _ = b.handover_a();
    /// ```
    pub const fn handover_a(self) -> ([Instruction; 3], Banks<Loaded, B>) {
        (
            handover_after(
                Bits::of::<{ cond::UNPACKER0_BUSY }>(),
                Bits::of::<{ cond::SRCA_NOT_UNPACKER }>(),
                UNPACKER0,
            ),
            banks(),
        )
    }

    /// More of the `SrcA` operand, still keeping the bank.
    pub const fn unpack_a_partial(
        self,
        base: typed::UnpacrRegular,
    ) -> (Instruction, Banks<Filling, B>) {
        (unpacr(UNPACKER0, false, base), banks())
    }

    /// The last of the `SrcA` operand, handing the bank to the Matrix Unit.
    pub const fn unpack_a(self, base: typed::UnpacrRegular) -> (Instruction, Banks<Loaded, B>) {
        (unpacr(UNPACKER0, true, base), banks())
    }
}

// --- Unpacker 1: `SrcB` --------------------------------------------------------

impl<A> Banks<A, Empty> {
    /// Unpack a whole `SrcB` operand and hand it to the Matrix Unit.
    pub const fn unpack_b(self, base: typed::UnpacrRegular) -> (Instruction, Banks<A, Loaded>) {
        (unpacr(UNPACKER1, true, base), banks())
    }

    /// Unpack part of a `SrcB` operand, keeping the bank.
    pub const fn unpack_b_partial(
        self,
        base: typed::UnpacrRegular,
    ) -> (Instruction, Banks<A, Filling>) {
        (unpacr(UNPACKER1, false, base), banks())
    }
}

impl<A> Banks<A, Filling> {
    /// Publish staged B. Same configuration and scheduling preconditions as
    /// [`Banks::handover_a`], using unpacker 1, C2/C6 and SRCB_SET.Base.
    /// Uses the same measured Blackhole profile as A, with unpacker 1 selected.
    ///
    /// ```compile_fail
    /// use tt_isa::matrix::Banks;
    /// let _ = Banks::after_reset().handover_b();
    /// ```
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.handover_b();
    /// let _ = b.handover_b();
    /// ```
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.unpacr_nop_zerosrc_b();
    /// let _ = b.handover_b();
    /// ```
    pub const fn handover_b(self) -> ([Instruction; 3], Banks<A, Loaded>) {
        (
            handover_after(
                Bits::of::<{ cond::UNPACKER1_BUSY }>(),
                Bits::of::<{ cond::SRCB_NOT_UNPACKER }>(),
                UNPACKER1,
            ),
            banks(),
        )
    }

    pub const fn unpack_b_partial(
        self,
        base: typed::UnpacrRegular,
    ) -> (Instruction, Banks<A, Filling>) {
        (unpacr(UNPACKER1, false, base), banks())
    }

    pub const fn unpack_b(self, base: typed::UnpacrRegular) -> (Instruction, Banks<A, Loaded>) {
        (unpacr(UNPACKER1, true, base), banks())
    }
}

/// SrcB addressing within an aligned 8×16 elementwise block.
/// ELW consumers require both loaded banks and release ownership in their types.
///
/// ```compile_fail
/// use tt_isa::{matrix::{Banks,SrcBroadcast},isa::generated::typed::Elwadd};
/// let _ = Banks::after_reset().elwadd(Elwadd::ZERO,SrcBroadcast::None);
/// ```
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SrcBroadcast {
    None,
    Row,
    Column,
    Scalar,
}

impl SrcBroadcast {
    /// Whether every row of the block reads `SrcB`'s first.
    pub const fn row(self) -> bool {
        matches!(self, Self::Row | Self::Scalar)
    }
    /// Whether every column of the block reads `SrcB`'s first.
    pub const fn column(self) -> bool {
        matches!(self, Self::Column | Self::Scalar)
    }
    pub const fn coordinate(self, row: usize, col: usize) -> (usize, usize) {
        (
            if self.row() { 0 } else { row },
            if self.column() { 0 } else { col },
        )
    }
}

// The caller supplies addressing/accumulation fields; ownership and broadcast
// fields are always overwritten by the typed consumer.
macro_rules! elw_consumer {
    ($operands:ident, $word:ident, $keep:ident, $a:ident, $b:ident, $both:ident) => {
        const fn $word(
            flip_a: bool,
            flip_b: bool,
            base: typed::$operands,
            broadcast: SrcBroadcast,
        ) -> Instruction {
            typed::$operands {
                flip_src_a: Bits::flag(flip_a),
                flip_src_b: Bits::flag(flip_b),
                broadcast_src_b_row: Bits::flag(broadcast.row()),
                broadcast_src_b_col0: Bits::flag(broadcast.column()),
                ..base
            }
            .encode()
        }

        impl Banks<Loaded, Loaded> {
            pub const fn $keep(
                self,
                base: typed::$operands,
                broadcast: SrcBroadcast,
            ) -> (Instruction, Self) {
                ($word(false, false, base, broadcast), banks())
            }
            pub const fn $a(
                self,
                base: typed::$operands,
                broadcast: SrcBroadcast,
            ) -> (Instruction, Banks<Empty, Loaded>) {
                ($word(true, false, base, broadcast), banks())
            }
            pub const fn $b(
                self,
                base: typed::$operands,
                broadcast: SrcBroadcast,
            ) -> (Instruction, Banks<Loaded, Empty>) {
                ($word(false, true, base, broadcast), banks())
            }
            pub const fn $both(
                self,
                base: typed::$operands,
                broadcast: SrcBroadcast,
            ) -> (Instruction, Banks<Empty, Empty>) {
                ($word(true, true, base, broadcast), banks())
            }
        }
    };
}
elw_consumer!(
    Elwadd,
    elwadd_word,
    elwadd,
    elwadd_release_a,
    elwadd_release_b,
    elwadd_release_both
);
elw_consumer!(
    Elwsub,
    elwsub_word,
    elwsub,
    elwsub_release_a,
    elwsub_release_b,
    elwsub_release_both
);
elw_consumer!(
    Elwmul,
    elwmul_word,
    elwmul,
    elwmul_release_a,
    elwmul_release_b,
    elwmul_release_both
);

// --- Matrix Unit consumers -----------------------------------------------------

impl Banks<Loaded, Loaded> {
    /// Copy one or four aligned SrcB rows to SrcA, retaining both banks.
    ///
    /// ```compile_fail
    /// use tt_isa::isa::Bits;
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.unpack_b_partial(typed::UnpacrRegular::ZERO);
    /// let _ = b.movb2a(Bits::ZERO, Bits::ZERO, true, Bits::ZERO);
    /// ```
    ///
    /// ```compile_fail
    /// use tt_isa::isa::Bits;
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a_partial(typed::UnpacrRegular::ZERO);
    /// let (_, b) = b.unpack_b(typed::UnpacrRegular::ZERO);
    /// let _ = b.movb2a(Bits::ZERO, Bits::ZERO, true, Bits::ZERO);
    /// ```
    ///
    /// ```compile_fail
    /// use tt_isa::isa::Bits;
    /// use tt_isa::matrix::Banks;
    /// let _ = Banks::after_reset().movb2a(Bits::ZERO, Bits::ZERO, false, Bits::ZERO);
    /// ```
    pub const fn movb2a(
        self,
        src_a_row: Bits<6>,
        addr_mod: Bits<3>,
        four_rows: bool,
        src_b_row: Bits<6>,
    ) -> (Instruction, Self) {
        (
            typed::movb2_a(src_a_row, addr_mod, Bits::flag(four_rows), src_b_row),
            banks(),
        )
    }

    /// `GMPOOL`, keeping both sources for accumulation. Scaling, NaNs and
    /// partial argmax follow the matrix-unit contract, not IEEE max.
    pub const fn gmpool(self, base: typed::Gmpool) -> (Instruction, Self) {
        (
            typed::Gmpool {
                flip_src_a: Bits::ZERO,
                flip_src_b: Bits::ZERO,
                ..base
            }
            .encode(),
            banks(),
        )
    }

    /// `GAPOOL`'s four-row matrix product, keeping both sources. A mean
    /// requires an explicit SrcB matrix of averaging weights.
    pub const fn gapool(self, addr_mod: Bits<3>, dst_row: Bits<10>) -> (Instruction, Self) {
        (
            typed::gapool(Bits::ZERO, Bits::ZERO, addr_mod, dst_row),
            banks(),
        )
    }

    /// `MVMUL`, keeping both operands. `base` carries `DstRow`, `AddrMod` and
    /// `BroadcastSrcBRow`; the flip bits are set here.
    pub const fn mvmul(self, base: typed::Mvmul) -> (Instruction, Self) {
        (mvmul(false, false, base), banks())
    }

    /// `MVMUL`, then hand `SrcA` back.
    pub const fn mvmul_release_a(self, base: typed::Mvmul) -> (Instruction, Banks<Empty, Loaded>) {
        (mvmul(true, false, base), banks())
    }

    /// `MVMUL`, then hand `SrcB` back -- the usual step through `SrcB` blocks
    /// against one `SrcA`.
    pub const fn mvmul_release_b(self, base: typed::Mvmul) -> (Instruction, Banks<Loaded, Empty>) {
        (mvmul(false, true, base), banks())
    }

    /// `MVMUL`, then hand both back.
    pub const fn mvmul_release_both(
        self,
        base: typed::Mvmul,
    ) -> (Instruction, Banks<Empty, Empty>) {
        (mvmul(true, true, base), banks())
    }
}

impl<B> Banks<Loaded, B> {
    /// Copy one or four aligned Dst rows to SrcA, retaining ownership.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_a_partial(typed::UnpacrRegular::ZERO);
    /// let _ = b.movd2a(typed::Movd2A::ZERO);
    /// ```
    /// The measured encoder checks row and modifier field widths.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let _ = Banks::after_reset().movd2a(typed::Movd2A::ZERO);
    /// ```
    pub const fn movd2a(self, base: typed::Movd2A) -> (Instruction, Self) {
        (base.encode(), banks())
    }

    /// `MOVA2D`: copy `SrcA` rows into `Dst`. Does not flip, so the operand stays
    /// [`Loaded`] -- the step the accidental bank mix-up was missing.
    pub const fn mova2d(self, base: typed::Mova2D) -> (Instruction, Self) {
        (base.encode(), banks())
    }

    /// `SETRWC` with only `FlipSrcA`: hand `SrcA` back without consuming it again.
    pub const fn release_a(self) -> (Instruction, Banks<Empty, B>) {
        (release(true, false), banks())
    }
}

impl<A> Banks<A, Loaded> {
    /// Copy one or four aligned Dst rows to SrcB, retaining ownership.
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let (_, b) = Banks::after_reset().unpack_b_partial(typed::UnpacrRegular::ZERO);
    /// let _ = b.movd2b(typed::Movd2B::ZERO);
    /// ```
    ///
    /// ```compile_fail
    /// use tt_isa::{matrix::Banks, isa::generated::typed};
    /// let _ = Banks::after_reset().movd2b(typed::Movd2B::ZERO);
    /// ```
    pub const fn movd2b(self, base: typed::Movd2B) -> (Instruction, Self) {
        (base.encode(), banks())
    }

    /// Transpose the aligned 16x16 block in SrcB rows 16..32, keeping
    /// ownership. This moves reduced-precision Src datums, not F32 words.
    /// The page describes both chips (`TRNSPSRCB.md`).
    ///
    /// ```compile_fail
    /// use tt_isa::matrix::Banks;
    /// let _ = Banks::after_reset().transpose_b();
    /// ```
    pub const fn transpose_b(self) -> (Instruction, Self) {
        (typed::trnspsrcb(), banks())
    }

    /// `MOVB2D`: copy `SrcB` rows into `Dst`. Does not flip.
    pub const fn movb2d(self, base: typed::Movb2D) -> (Instruction, Self) {
        (base.encode(), banks())
    }

    /// `SETRWC` with only `FlipSrcB`.
    pub const fn release_b(self) -> (Instruction, Banks<A, Empty>) {
        (release(false, true), banks())
    }
}

/// The documented TRNSPSRCB permutation on raw Src datums. Rows 0..16
/// remain untouched; format conversion belongs to the unpacker model.
pub fn transpose_b_reference(src: &mut [[u32; 16]; 32]) {
    for i in 0..16 {
        for j in 0..i {
            let a = src[16 + i][j];
            src[16 + i][j] = src[16 + j][i];
            src[16 + j][i] = a;
        }
    }
}

/// The rules, each watched failing by removing it.
///
/// A `SrcA` operand cannot be unpacked twice without being consumed:
///
/// ```compile_fail
/// use tt_isa::isa::generated::typed::UnpacrRegular;
/// use tt_isa::matrix::Banks;
/// let (_, b) = Banks::after_reset().unpack_a(UnpacrRegular::ZERO);
/// let _ = b.unpack_a(UnpacrRegular::ZERO);
/// ```
///
/// `MVMUL` needs both operands:
///
/// ```compile_fail
/// use tt_isa::isa::generated::typed::{Mvmul, UnpacrRegular};
/// use tt_isa::matrix::Banks;
/// let (_, b) = Banks::after_reset().unpack_a(UnpacrRegular::ZERO);
/// let _ = b.mvmul(Mvmul::ZERO);
/// ```
///
/// A non-flipping move leaves the bank with the Matrix Unit, so the next unpack
/// must wait for a release -- the accidental bank mix-up, now a type error:
///
/// ```compile_fail
/// use tt_isa::isa::Bits;
/// use tt_isa::isa::generated::typed::{Mova2D, UnpacrRegular};
/// use tt_isa::matrix::Banks;
/// let (_, b) = Banks::after_reset().unpack_a(UnpacrRegular::ZERO);
/// let (_, b) = b.mova2d(Mova2D { move8_rows: Bits::ONE, ..Mova2D::ZERO });
/// let _ = b.unpack_a(UnpacrRegular::ZERO);
/// ```
///
/// `UnpackToDst` cannot run while a `SrcA` operand is half-staged:
///
/// ```compile_fail
/// use tt_isa::isa::generated::typed::UnpacrRegular;
/// use tt_isa::matrix::Banks;
/// let (_, b) = Banks::after_reset().unpack_a_partial(UnpacrRegular::ZERO);
/// let _ = b.unpack_to_dst(UnpacrRegular::ZERO);
/// ```
///
/// And the legal sequence the gates use compiles:
///
/// ```
/// use tt_isa::isa::Bits;
/// use tt_isa::isa::generated::typed::{Mova2D, Mvmul, UnpacrRegular};
/// use tt_isa::matrix::Banks;
/// let (_, b) = Banks::after_reset().unpack_a(UnpacrRegular::ZERO);
/// let (_, b) = b.unpack_b(UnpacrRegular::ZERO);
/// let (_, b) = b.mvmul(Mvmul::ZERO);
/// let (_, b) = b.mvmul_release_both(Mvmul::ZERO);
/// let (_, b) = b.unpack_a(UnpacrRegular::ZERO);
/// let (_, b) = b.mova2d(Mova2D { move8_rows: Bits::ONE, ..Mova2D::ZERO });
/// let (_, _b) = b.release_a();
/// ```
pub mod rules {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::generated::encode;

    #[test]
    fn histogram_reset_is_the_measured_operand_free_word() {
        assert_eq!(clear_exponent_history().word(), 0x21000000);
    }

    #[test]
    fn unpack_sets_the_unpacker_the_flip_and_the_last_bit() {
        let (i, b) = Banks::after_reset().unpack_a(typed::UnpacrRegular::ZERO);
        let flip = encode::UnpacrRegular::ZERO.flip_src(1).encode().unwrap();
        assert_eq!(i.word(), flip.word());
        let (i, _) = b.unpack_b_partial(typed::UnpacrRegular::ZERO);
        let one = encode::UnpacrRegular::ZERO
            .which_unpacker(1)
            .encode()
            .unwrap();
        assert_eq!(i.word(), one.word());
    }

    #[test]
    fn mvmul_flips_exactly_what_its_name_says() {
        let loaded = || -> Banks<Loaded, Loaded> { banks() };
        let word = |a, b| {
            encode::Mvmul::ZERO
                .flip_src_a(a)
                .flip_src_b(b)
                .encode()
                .unwrap()
                .word()
        };
        assert_eq!(loaded().mvmul(typed::Mvmul::ZERO).0.word(), word(0, 0));
        assert_eq!(
            loaded().mvmul_release_a(typed::Mvmul::ZERO).0.word(),
            word(1, 0)
        );
        assert_eq!(
            loaded().mvmul_release_b(typed::Mvmul::ZERO).0.word(),
            word(0, 1)
        );
        assert_eq!(
            loaded().mvmul_release_both(typed::Mvmul::ZERO).0.word(),
            word(1, 1)
        );
    }

    #[test]
    fn a_caller_cannot_set_the_flip_bits_through_the_base() {
        let base = typed::Mvmul {
            flip_src_a: Bits::ONE,
            flip_src_b: Bits::ONE,
            ..typed::Mvmul::ZERO
        };
        let loaded: Banks<Loaded, Loaded> = banks();
        let (i, _) = loaded.mvmul(base);
        assert_eq!(i.word(), encode::Mvmul::ZERO.encode().unwrap().word());
        let base = typed::UnpacrRegular {
            flip_src: Bits::ONE,
            which_unpacker: Bits::ONE,
            ..typed::UnpacrRegular::ZERO
        };
        let (i, _) = Banks::after_reset().unpack_a_partial(base);
        assert_eq!(
            i.word(),
            encode::UnpacrRegular::ZERO.encode().unwrap().word()
        );
    }
}

/// Independent ports of the pinned MOVD2A/MOVD2B/MOVB2A functional models,
/// with the step97 both-card correction for unaligned Src write addresses.
/// Inputs use physical Dst/Src bit layouts, rather than IEEE float bits.
pub mod moves {
    /// Destination-to-source conversion style (MOVD2B also uses SrcA's format).
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub enum Style {
        Bf16,
        Fp16,
        Tf32,
    }

    /// Blackhole row arguments plus RWC/base offsets. Only the read side
    /// aligns a four-row block; the Src write side wraps without alignment.
    /// Step97 on both cards corrects the pinned model's write-side alignment
    /// (see docs/learnings/ttsim-divergence.md, row 123).
    pub const fn rows(dst: u32, src: u32, four: bool) -> (usize, usize, usize) {
        if four {
            ((dst & 0x3fc) as usize, (src & 0x3f) as usize, 4)
        } else {
            ((dst & 0x3ff) as usize, (src & 0x3f) as usize, 1)
        }
    }

    /// One physical Dst datum. Unsupported 16-bit/TF32 and low-half forms
    /// return None, matching the specification's undefined behavior.
    pub const fn dst_to_src(mut x: u32, wide: bool, low: bool, style: Style) -> Option<u32> {
        if !wide && (low || matches!(style, Style::Tf32)) {
            return None;
        }
        if wide {
            if low {
                x = (x << 16) | (x & 0xffff);
            }
            if matches!(style, Style::Tf32) {
                if low {
                    return Some(x & 0x1fff);
                }
                x >>= 13;
                return Some((x & 0x7f800) | ((x & 7) << 8) | ((x & 0x7f8) >> 3));
            }
            x >>= 16;
        }
        Some(match style {
            Style::Bf16 => ((x & 0xff00) << 3) | (x & 0xff),
            Style::Fp16 => ((x & 0xffe0) << 3) | (x & 0x1f),
            Style::Tf32 => unreachable!(),
        })
    }

    /// Blackhole TruncateSrc is the identity for every format. MOVB2A flushes
    /// zero-exponent datums (including signed zero) first when enabled.
    pub const fn b_to_a(x: u32, flush_denormals: bool) -> u32 {
        if flush_denormals && x & 0xff == 0 {
            0
        } else {
            x
        }
    }

    /// MOVB2A on raw Blackhole Src datums, with independent six-bit row
    /// wrapping on both banks, alignment on the read side and column masks.
    pub fn copy_b(
        src_b: &[[u32; 16]; 64],
        src_a: &mut [[u32; 16]; 64],
        a_row: u32,
        b_row: u32,
        four: bool,
        lane_masks: [u8; 8],
        flush: bool,
    ) {
        let mask = if four { 0x3c } else { 0x3f };
        let a = (a_row & 0x3f) as usize;
        let b = (b_row & mask) as usize;
        for r in 0..if four { 4 } else { 1 } {
            for c in 0..16 {
                if lane_masks[c / 2] & (1 << (c & 1)) == 0 {
                    src_a[(a + r) & 63][c] = b_to_a(src_b[b + r][c], flush);
                }
            }
        }
    }

    /// Apply a MOVD2A/B to a 1024-row logical Dst view and a Src bank. Each
    /// lane pair's two mask bits inhibit the corresponding column writes.
    pub fn copy_dst(
        dst: &[[u32; 16]; 1024],
        src: &mut [[u32; 16]; 64],
        row_args: (u32, u32, bool),
        lane_masks: [u8; 8],
        style: Style,
        wide: bool,
        low: bool,
    ) -> Option<()> {
        let (d, s, n) = rows(row_args.0, row_args.1, row_args.2);
        for r in 0..n {
            for c in 0..16 {
                if lane_masks[c / 2] & (1 << (c & 1)) == 0 {
                    src[(s + r) & 63][c] = dst_to_src(dst[d + r][c], wide, low, style)?;
                }
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod register_move_tests {
    use super::*;
    use crate::isa::generated::encode;

    #[test]
    fn checked_moves_keep_banks_and_measured_fields() {
        for four in [false, true] {
            for modifier in 0..8 {
                let (_, b) = Banks::after_reset().unpack_a(typed::UnpacrRegular::ZERO);
                let (_, b) = b.unpack_b(typed::UnpacrRegular::ZERO);
                let base = encode::Movd2A::ZERO
                    .move4_rows(u32::from(four))
                    .src_row(63)
                    .dst_row(1023)
                    .addr_mod(modifier);
                let (a, b) = b.movd2a(base.checked().unwrap());
                assert_eq!(a.word(), base.encode().unwrap().word());
                assert_eq!(a.word() & (7 << 14), modifier << 14);
                let base = encode::Movd2B::ZERO
                    .move4_rows(u32::from(four))
                    .src_row(63)
                    .dst_row(1023)
                    .addr_mod(modifier);
                let (i, b) = b.movd2b(base.checked().unwrap());
                assert_eq!(i.word(), base.encode().unwrap().word());
                let (i, b) = b.movb2a(Bits::MAX, Bits::new(modifier).unwrap(), four, Bits::MAX);
                assert_eq!(
                    i.word(),
                    encode::movb2_a(63, modifier, u32::from(four), 63)
                        .unwrap()
                        .word()
                );
                let (_, b) = b.release_a();
                let _ = b.release_b();
            }
        }
        assert!(encode::Movd2A::ZERO.src_row(64).checked().is_err());
        assert!(encode::Movd2B::ZERO.dst_row(1024).checked().is_err());
    }
}
