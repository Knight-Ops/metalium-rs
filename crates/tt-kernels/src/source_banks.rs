//! Bounded source-bank diagnostics. No tensor dispatch or recovery changes.
//! T0 retires staged reads before T1 clears unpacker-owned banks; declared
//! semaphores serialize clear, handover, readback and explicit release.
use crate::{
    datapath::{self, Unpacker, UNPACK},
    emit,
    l1::Requirements,
    runtime::SemaphoreInit,
};
use tt_isa::{
    backend::{thread_entry, Before, ConfigWords},
    cfg::generated::{alu, thread},
    constant,
    isa::{
        generated::typed::{Mova2D, Movb2D, Setrwc},
        Bits, Instruction,
    },
    matrix::{Banks, Empty, Filling, Loaded, ShiftBMode},
    sync::{self, Semaphore, Unit},
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Selection {
    A,
    B,
    Both,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Clear {
    None,
    UnpackerMatrix,
    UnpackerNop,
    Matrix,
}

/// Experimental publication of selected operands; others use final FlipSrc.
/// The candidate NOP encoding awaits isolated Blackhole silicon validation.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Handover {
    Regular,
    Explicit(Selection),
}

pub struct Diagnostic {
    pub unpack: Vec<Instruction>,
    pub math: Vec<Instruction>,
    pub init: Vec<SemaphoreInit>,
    pub input: u64,
    pub banks: Banks<Empty, Empty>,
}

/// Seed both banks with TF32 sentinels, then run four alternating-bank rounds
/// with explicit TF32/BF16 setup. Rounds 0 and 3 stage 512 datums and clear;
/// rounds 1 and 2 refill only row 0, observing the untouched opposite bank and
/// the previously cleared bank. Read one aligned 16-row `capture_block` of
/// `capture_operand` in `capture_round`. A uses two eight-row moves, B sixteen
/// single-row moves. Repeating captures observes every physical row and round.
/// `shift` applies two shifts at (63+RWC.SrcB)&63 with modifier 1 or 4
/// advancing SrcB by one, then two repeated shifts of row 0 with modifier 0.
/// All formats and modifier state are initialized even across consecutive runs.
pub fn diagnostic(
    clear: Clear,
    selection: Selection,
    formats: [u32; 4],
    shift: Option<(ShiftBMode, u32)>,
    capture_round: usize,
    capture_operand: Selection,
    capture_block: u32,
) -> Diagnostic {
    Rounds {
        clear,
        selection,
        shift: shift.map(|(mode, modifier)| {
            let modifier = match modifier {
                1 => Bits::ONE,
                4 => Bits::of::<4>(),
                _ => panic!("address modifiers 1 and 4 step SrcB, not {modifier}"),
            };
            (mode, modifier)
        }),
        handover: Handover::Regular,
        multipart: false,
        configure_b_base: false,
        capture: Capture::new(capture_round, capture_operand, capture_block),
    }
    .run(formats)
}

/// Identical staged contents for final regular FlipSrc and explicit handover.
/// No clears are permitted: explicit publication requires a Filling claim.
/// `multipart` re-stages the same range before the final row, testing retirement
/// of multiple regular UNPACRs. It does not concatenate disjoint ranges.
/// Both source bases are established
/// at entry; ADC state and output formats are initialized each round. All
/// operands are released before returning.
/// Explicit mode uses the measured Blackhole non-clearing profile. Output
/// format remains a builder invariant; ownership types cannot inspect it.
pub fn handover_diagnostic(
    handover: Handover,
    formats: [u32; 4],
    multipart: bool,
    capture_round: usize,
    capture_operand: Selection,
    capture_block: u32,
) -> Diagnostic {
    Rounds {
        clear: Clear::None,
        selection: Selection::Both,
        shift: None,
        handover,
        multipart,
        configure_b_base: true,
        capture: Capture::new(capture_round, capture_operand, capture_block),
    }
    .run(formats)
}

/// Rounds that seed both banks of both operands before the four that a diagnostic is about.
const SEED_ROUNDS: usize = 2;

/// Which sixteen rows are read back, and after which of the four rounds.
struct Capture {
    round: usize,
    operand: Selection,
    block: u32,
}

impl Capture {
    fn new(round: usize, operand: Selection, block: u32) -> Self {
        assert!(round < 4);
        assert!(block < 4);
        assert!(operand != Selection::Both);
        Self {
            round,
            operand,
            block,
        }
    }
}

/// What every round of a diagnostic does.
struct Rounds {
    clear: Clear,
    selection: Selection,
    /// The shift, and the address modifier that steps `SrcB` by one after it.
    shift: Option<(ShiftBMode, Bits<3>)>,
    handover: Handover,
    multipart: bool,
    configure_b_base: bool,
    capture: Capture,
}

/// The two roles' instructions. One moved [`Banks`] value tracks both streams at construction time.
struct Streams {
    unpack: Vec<Instruction>,
    math: Vec<Instruction>,
}

/// What orders the roles: each is posted once the work it names has retired.
struct Fences {
    staged: Semaphore,
    cleared: Semaphore,
    loaded: Semaphore,
    released: Semaphore,
}

/// Address modifiers 0, 1 and 4 written whole, including all clear, carry and fidelity bits: 1 and 4
/// step `SrcB` by one row.
const MODIFIERS: [Instruction; 6] = [
    constant!(thread_entry(&[(thread::ADDR_MOD_AB_SEC0_SrcBIncr, 0)])),
    constant!(thread_entry(&[(thread::ADDR_MOD_DST_SEC0_DestIncr, 0)])),
    constant!(thread_entry(&[(thread::ADDR_MOD_AB_SEC1_SrcBIncr, 1)])),
    constant!(thread_entry(&[(thread::ADDR_MOD_DST_SEC1_DestIncr, 0)])),
    constant!(thread_entry(&[(thread::ADDR_MOD_AB_SEC4_SrcBIncr, 1)])),
    constant!(thread_entry(&[(thread::ADDR_MOD_DST_SEC4_DestIncr, 0)])),
];

/// `datums` datums of both operands a run.
fn run_of(datums: u32) -> [Instruction; 2] {
    [Unpacker::SrcA, Unpacker::SrcB].map(|u| datapath::set_adc_x(u, 0, datums - 1))
}

impl Rounds {
    fn run(&self, formats: [u32; 4]) -> Diagnostic {
        assert!(formats.iter().all(|f| matches!(f, 4 | 5)));
        let mut req = Requirements::new(1);
        let input = req.scratch("source image", 16 + 512 * 4, 16, 0..1);
        let staged = req.semaphore("staged source retired", 0, 0..1);
        let cleared = req.semaphore("matrix clear retired", 0, 0..1);
        let loaded = req.semaphore("source handover retired", 0, 0..1);
        let released = req.semaphore("source release retired", 0, 0..1);
        let plan = req
            .plan(crate::l1::arena())
            .expect("one tile and four semaphores fit an empty arena");
        let fences = Fences {
            staged: plan.semaphore(staged),
            cleared: plan.semaphore(cleared),
            loaded: plan.semaphore(loaded),
            released: plan.semaphore(released),
        };
        let input = plan.addr(input);
        // src_thread_config establishes A.Base=0 and configuration bank 0.
        let mut s = Streams {
            unpack: datapath::src_thread_config(),
            math: crate::matmul::math_prelude(),
        };
        if self.configure_b_base {
            s.unpack
                .push(constant!(thread_entry(&[(thread::SRCB_SET_Base, 0)])));
        }
        s.math.extend(MODIFIERS);
        let mut banks = Banks::after_reset();
        for (round, format) in [4, 4].into_iter().chain(formats).enumerate() {
            if round != 0 {
                s.unpack
                    .extend(sync::take(fences.released, Before::EVERYTHING));
            }
            configure(&mut s.unpack, input.into(), format);
            if round < SEED_ROUNDS {
                // Src contents survive programs. Establish every row of both
                // physical banks with current-bank NOP zeros before seeding.
                let (a, next) = banks.unpacr_nop_zerosrc_a();
                let (b, next) = next.unpacr_nop_zerosrc_b();
                s.unpack.extend([a, b]);
                banks = next;
            }
            let staged = self.stage(&mut s, &fences, banks, round);
            let loaded = self.load(&mut s, &fences, staged, round);
            banks = self.consume(&mut s, &fences, loaded, round);
        }
        s.unpack
            .extend(sync::take(fences.released, Before::EVERYTHING));
        Diagnostic {
            unpack: s.unpack,
            math: s.math,
            init: plan.semaphore_init(),
            input: input.into(),
            banks,
        }
    }

    /// The clear of a round: of the first and the last of the four.
    fn clear_in(&self, round: usize) -> Clear {
        match round {
            2 | 5 => self.clear,
            _ => Clear::None,
        }
    }

    /// The round's datums unpacked into both operands, neither bank handed over.
    fn stage(
        &self,
        s: &mut Streams,
        fences: &Fences,
        banks: Banks<Empty, Empty>,
        round: usize,
    ) -> Banks<Filling, Filling> {
        let run = run_of(if matches!(round, 3 | 4) { 16 } else { 512 });
        s.unpack.extend(run);
        let (a, banks) = banks.unpack_a_partial(UNPACK);
        let (b, mut banks) = banks.unpack_b_partial(UNPACK);
        s.unpack.extend([a, b]);
        if self.multipart {
            // Each regular UNPACR restarts its output address on this path.
            // Re-stage the same range to exercise multiple retired partials
            // while retaining identical contents in the regular control.
            s.unpack.extend(run);
            let (a, next) = banks.unpack_a_partial(UNPACK);
            let (b, next) = next.unpack_b_partial(UNPACK);
            s.unpack.extend([a, b]);
            banks = next;
        }
        s.unpack.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        s.unpack.push(emit::wait_for_unpacker1(Before::EVERYTHING));
        s.unpack.push(sync::post(fences.staged));
        banks
    }

    /// The round's clear while the unpackers own the banks, a last row of each operand, and both
    /// handed to the Matrix Unit.
    ///
    /// T1 may clear only after the staged-data publication, and T0 waits for its retirement before
    /// refilling.
    fn load(
        &self,
        s: &mut Streams,
        fences: &Fences,
        banks: Banks<Filling, Filling>,
        round: usize,
    ) -> Banks<Loaded, Loaded> {
        s.math.extend(sync::take(fences.staged, Before::EVERYTHING));
        s.unpack
            .extend(sync::take(fences.cleared, Before::EVERYTHING));
        s.unpack.extend(run_of(16));
        // `Banks` before it depends on what was cleared.
        macro_rules! flipped {
            ($banks:expr) => {{
                let (a, banks) = $banks.unpack_a(UNPACK);
                let (b, banks) = banks.unpack_b(UNPACK);
                s.unpack.extend([a, b]);
                banks
            }};
        }
        let loaded = match (self.handover, self.clear_in(round), self.selection) {
            (Handover::Explicit(selected), ..) => explicit(&mut s.unpack, banks, selected),
            (Handover::Regular, Clear::UnpackerMatrix, Selection::A) => {
                let (i, banks) = banks.zerosrc_unpacker_a();
                s.math.push(i);
                flipped!(banks)
            }
            (Handover::Regular, Clear::UnpackerMatrix, Selection::B) => {
                let (i, banks) = banks.zerosrc_unpacker_b();
                s.math.push(i);
                flipped!(banks)
            }
            (Handover::Regular, Clear::UnpackerMatrix, Selection::Both) => {
                let (i, banks) = banks.zerosrc_unpacker_both();
                s.math.push(i);
                flipped!(banks)
            }
            (Handover::Regular, Clear::UnpackerNop, Selection::A) => {
                let (i, banks) = banks.unpacr_nop_zerosrc_a();
                s.unpack.push(i);
                flipped!(banks)
            }
            (Handover::Regular, Clear::UnpackerNop, Selection::B) => {
                let (i, banks) = banks.unpacr_nop_zerosrc_b();
                s.unpack.push(i);
                flipped!(banks)
            }
            (Handover::Regular, Clear::UnpackerNop, Selection::Both) => {
                let (a, banks) = banks.unpacr_nop_zerosrc_a();
                let (b, banks) = banks.unpacr_nop_zerosrc_b();
                s.unpack.extend([a, b]);
                flipped!(banks)
            }
            (Handover::Regular, Clear::None | Clear::Matrix, _) => flipped!(banks),
        };
        s.math
            .extend(sync::post_after(Unit::Matrix, fences.cleared));
        s.unpack.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        s.unpack
            .extend(sync::post_after(Unit::Unpacker1, fences.loaded));
        loaded
    }

    /// The round's clear by the Matrix Unit, the shifts, the rows to capture, and both banks given
    /// back.
    fn consume(
        &self,
        s: &mut Streams,
        fences: &Fences,
        mut banks: Banks<Loaded, Loaded>,
        round: usize,
    ) -> Banks<Empty, Empty> {
        let math = &mut s.math;
        math.extend(sync::take(fences.loaded, Before::EVERYTHING));
        if self.clear_in(round) == Clear::Matrix {
            let (i, next) = match self.selection {
                Selection::A => banks.zerosrc_matrix_a(),
                Selection::B => banks.zerosrc_matrix_b(),
                Selection::Both => banks.zerosrc_matrix_both(),
            };
            math.push(i);
            banks = next;
        }
        if let Some((mode, step)) = self.shift.filter(|_| round >= SEED_ROUNDS) {
            for (counter, row, modifier) in [
                (Bits::ONE, Bits::MAX, step),
                (Bits::ZERO, Bits::ZERO, Bits::ZERO),
            ] {
                let at = Setrwc {
                    src_b: Bits::ONE,
                    src_b_val: counter,
                    ..Setrwc::ZERO
                };
                math.push(at.encode());
                for _ in 0..2 {
                    let (i, next) = banks.shiftxb(row, modifier, mode);
                    math.push(i);
                    banks = next;
                }
            }
        }
        let origin = Setrwc {
            src_a: Bits::ONE,
            src_b: Bits::ONE,
            dst: Bits::ONE,
            ..Setrwc::ZERO
        };
        math.push(origin.encode());
        if round == self.capture.round + SEED_ROUNDS {
            banks = self.capture.read(math, banks);
        }
        // Exercise separate A/B releases as well as the both-operands form.
        let empty = if round % 2 == 0 {
            let (i, empty) = banks.cleardvalid_both();
            math.push(i);
            empty
        } else {
            let (a, banks) = banks.cleardvalid_a();
            let (b, empty) = banks.cleardvalid_b();
            math.extend([a, b]);
            empty
        };
        math.extend(sync::post_after(Unit::Matrix, fences.released));
        empty
    }
}

/// Both operands' configuration for a round of `format`, their counters and formats from zero.
fn configure(unpack: &mut Vec<Instruction>, input: u64, format: u32) {
    let mut words = ConfigWords::new();
    for u in [Unpacker::SrcA, Unpacker::SrcB] {
        datapath::unpack_src_config(&mut words, u, datapath::flat_descriptor(512), input, format);
    }
    emit::built(words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1));
    unpack.extend(datapath::config_program(&words));
    unpack.push(emit::wait_for_config(Before::EVERYTHING));
    unpack.extend(datapath::clear_unpackers_adcs());
}

/// The final row of the regular control staged with the current bank kept, then `selected` published
/// by the NOP, which reads nothing, and the other operand by `FlipSrc`.
fn explicit(
    unpack: &mut Vec<Instruction>,
    banks: Banks<Filling, Filling>,
    selected: Selection,
) -> Banks<Loaded, Loaded> {
    let (a, banks) = banks.unpack_a_partial(UNPACK);
    let (b, banks) = banks.unpack_b_partial(UNPACK);
    unpack.extend([a, b]);
    let banks = if matches!(selected, Selection::A | Selection::Both) {
        let (sequence, banks) = banks.handover_a();
        unpack.extend(sequence);
        banks
    } else {
        let (i, banks) = banks.unpack_a(UNPACK);
        unpack.push(i);
        banks
    };
    if matches!(selected, Selection::B | Selection::Both) {
        let (sequence, banks) = banks.handover_b();
        unpack.extend(sequence);
        banks
    } else {
        let (i, banks) = banks.unpack_b(UNPACK);
        unpack.push(i);
        banks
    }
}

impl Capture {
    /// The block's sixteen rows into the first of `Dst`.
    fn read(
        &self,
        math: &mut Vec<Instruction>,
        mut banks: Banks<Loaded, Loaded>,
    ) -> Banks<Loaded, Loaded> {
        // ttsim accepts only eight-row MOVA2D.
        let rows = if self.operand == Selection::A { 8 } else { 1 };
        for dst in (0..16).step_by(rows) {
            let (src_row, dst_row) = (emit::src_row(self.block * 16 + dst), emit::dst_row(dst));
            let (i, next) = match self.operand {
                Selection::A => banks.mova2d(Mova2D {
                    move8_rows: Bits::ONE,
                    src_row,
                    dst_row,
                    ..Mova2D::ZERO
                }),
                _ => banks.movb2d(Movb2D {
                    src_row,
                    dst_row,
                    ..Movb2D::ZERO
                }),
            };
            math.push(i);
            banks = next;
        }
        banks
    }
}
