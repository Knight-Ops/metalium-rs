//! What an SFPU program computes, by the specification's functional models.
//!
//! [`Vector`] holds the state those models name -- `LReg[17][32]`, each lane's
//! `LaneFlags`, `UseLaneFlagsForLaneEnable` and flag stack (`VectorUnit.md`),
//! the issuing thread's `Dst` row counter and address modifiers (`RWCs.md`),
//! its replay buffer (`REPLAY.md`) and `Dst` itself -- and [`Vector::run`]
//! steps through a math thread's instruction stream, one functional model per
//! instruction, transcribed from each page. Anything it has no model for is
//! refused by name ([`InterpError::Unmodelled`]) rather than skipped: an
//! oracle that silently ignores an instruction would agree with a device that
//! did the same.
//!
//! An instruction is read once, into a typed `Op` (`interp/decode.rs`), and run by its group's
//! file: `moves.rs`, `float.rs`, `integer.rs`, `flags.rs`, `config.rs`.
//!
//! Two things are modelled as the hardware's defaults rather than in full:
//! `LaneConfig` is all zero (no row masks, no column exchange), and the `Dst`
//! address adjustments other than the row counter (`DEST_TARGET_REG_CFG_MATH`,
//! `DEST_REGW_BASE`, the stack pointer) are zero -- which is what every
//! program here runs with; a program that changed them would need them
//! modelled first.
//!
//! The arithmetic is `tt_isa::numerics::fma_bh`, itself held bit for bit to
//! the specification's `VectorUnitMAD.md` (`fma_oracle`).

use tt_isa::isa::generated::defs;
use tt_isa::isa::Instruction;

mod config;
mod decode;
mod flags;
mod float;
mod integer;
mod moves;

use decode::{Op, Replay};

/// `Dst` rows the model holds: the ten bits of a `Dst` row address.
pub const DST_ROWS: usize = 1024;

/// Why a program could not be run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpError {
    /// An instruction, or a mode of one, with no model here.
    Unmodelled { at: usize, what: String },
    /// A read of an `LReg` whose contents nothing has established: `LReg[8]`
    /// (a constant documented only as "0.8373"), or `LReg[11..15]` before an
    /// `SFPCONFIG`.
    Unknown { at: usize, lreg: u32 },
    /// Something the page calls `UndefinedBehavior`.
    Undefined { at: usize, what: &'static str },
}

impl std::fmt::Display for InterpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InterpError::Unmodelled { at, what } => {
                write!(f, "instruction {at}: no model for {what}")
            }
            InterpError::Unknown { at, lreg } => {
                write!(
                    f,
                    "instruction {at}: LReg[{lreg}] holds nothing established"
                )
            }
            InterpError::Undefined { at, what } => write!(f, "instruction {at}: undefined: {what}"),
        }
    }
}

impl std::error::Error for InterpError {}

/// Where a program is, for what an instruction is refused with.
#[derive(Copy, Clone)]
struct Site {
    at: usize,
    mnemonic: &'static str,
}

impl Site {
    fn of(at: usize, ins: Instruction) -> Site {
        Site {
            at,
            mnemonic: ins.def().mnemonic(),
        }
    }

    fn unmodelled(self, what: impl Into<String>) -> InterpError {
        InterpError::Unmodelled {
            at: self.at,
            what: what.into(),
        }
    }

    fn undefined(self, what: &'static str) -> InterpError {
        InterpError::Undefined { at: self.at, what }
    }

    /// `Mod1` as it is, or the refusal of one with a bit outside `defined`: the page reserves those
    /// (`NonContractualBehavior`), and says only what silicon happens to do with them now.
    fn modifier(self, mod1: u32, defined: u32) -> Result<u32, InterpError> {
        if mod1 & !defined != 0 {
            return Err(self.reserved(mod1));
        }
        Ok(mod1)
    }

    fn reserved(self, mod1: u32) -> InterpError {
        self.unmodelled(format!(
            "{} with reserved Mod1 {mod1} (NonContractualBehavior)",
            self.mnemonic
        ))
    }

    /// Refuse an `ins` with `VD >= 12`. While `LaneConfig.DISABLE_BACKDOOR_LOAD` is clear, as it
    /// is here, a device runs no such instruction but writes its word to
    /// `LoadMacroConfig.InstructionTemplate[VD - 12]` (`SFPCONFIG.md`, `LaneConfig`), which this
    /// model does not hold. `SFPCONFIG`, whose `VD` names what it configures, is the exception;
    /// `SFPLOADMACRO`, the other, has no `VD` of four bits.
    fn no_template_load(self, ins: Instruction) -> Result<(), InterpError> {
        if core::ptr::eq(ins.def(), &defs::SFPCONFIG) {
            return Ok(());
        }
        match ins.operand("VD") {
            Some(vd @ 12..) => Err(self.unmodelled(format!(
                "{} with VD {vd} (a backdoor template load)",
                self.mnemonic
            ))),
            _ => Ok(()),
        }
    }
}

/// The Vector Unit, its thread's counters, and `Dst`, as the models see them.
#[derive(Clone)]
pub struct Vector {
    /// `None` where nothing has established a register's contents.
    pub lreg: [Option<[u32; 32]>; 17],
    pub lane_flags: [bool; 32],
    pub use_flags: [bool; 32],
    pub stack: [Vec<(bool, bool)>; 32],
    /// `Dst32b`, `[row][column]`.
    pub dst: Vec<[u32; 16]>,
    /// `RWCs[thread].Dst`.
    pub rwc_dst: u32,
    /// `ADDR_MOD_DST_SEC[i].DestIncr`.
    pub dst_incr: [u32; 8],
    replay: [Option<Instruction>; 32],
    /// Per-lane hardware PRNG state. Unknown until a caller supplies a seed
    /// or an observed snapshot; software cannot assume silicon reset seeds.
    pub prng: Option<[u32; 32]>,
}

impl Default for Vector {
    fn default() -> Self {
        Self::new()
    }
}

impl Vector {
    /// The state a program starts from: general registers zero (the models'
    /// `0` -- a program must not read one it has not written, and the gates
    /// do not), the constants, every lane enabled by default, `Dst` zero.
    pub fn new() -> Self {
        let mut lreg: [Option<[u32; 32]>; 17] = [None; 17];
        for r in lreg.iter_mut().take(8) {
            *r = Some([0; 32]);
        }
        lreg[9] = Some([0; 32]);
        lreg[10] = Some([1.0f32.to_bits(); 32]);
        lreg[15] = Some(std::array::from_fn(|i| 2 * i as u32));
        Vector {
            lreg,
            lane_flags: [false; 32],
            use_flags: [false; 32],
            stack: std::array::from_fn(|_| Vec::new()),
            dst: vec![[0; 16]; DST_ROWS],
            rwc_dst: 0,
            dst_incr: [0; 8],
            replay: [None; 32],
            prng: None,
        }
    }

    fn lane_enabled(&self, lane: usize) -> bool {
        !self.use_flags[lane] || self.lane_flags[lane]
    }

    fn read(&self, site: Site, r: u32) -> Result<[u32; 32], InterpError> {
        self.lreg[r as usize].ok_or(InterpError::Unknown {
            at: site.at,
            lreg: r,
        })
    }

    /// Write lane-wise where enabled (`LaneEnabled`), and only to registers an
    /// instruction can write. The pages write `LReg[VD]` only `if (VD < 8)` (or 16,
    /// which only `SFPLOADMACRO` can name), so a write to `LReg[8..12]` is dropped
    /// here as there; [`Site::no_template_load`] has refused a higher `VD`.
    fn write(&mut self, vd: u32, v: [u32; 32], all_lanes: bool) {
        if vd >= 8 {
            return;
        }
        let en: [bool; 32] = std::array::from_fn(|l| all_lanes || self.lane_enabled(l));
        let r = self.lreg[vd as usize].get_or_insert([0; 32]);
        for l in 0..32 {
            if en[l] {
                r[l] = v[l];
            }
        }
    }

    /// Step the PRNG of every enabled lane, where its state is known.
    fn advance_prng(&mut self) {
        let Some(mut state) = self.prng else { return };
        for (lane, value) in state.iter_mut().enumerate() {
            if self.lane_enabled(lane) {
                *value = tt_isa::numerics::stochastic::advance(*value);
            }
        }
        self.prng = Some(state);
    }

    /// Run `program`, the math thread's stream. Instructions for other units
    /// that an SFPU program carries -- waits, semaphores -- have no effect on
    /// this state and are passed over by name.
    pub fn run(&mut self, program: &[Instruction]) -> Result<(), InterpError> {
        let mut at = 0;
        while let Some(&ins) = program.get(at) {
            let site = Site::of(at, ins);
            match Op::decode(site, ins)? {
                Op::Replay(replay) => at += self.replay(site, replay, &program[at + 1..])?,
                op => self.exec(site, op)?,
            }
            at += 1;
        }
        Ok(())
    }

    /// `REPLAY`, `next` the instructions after it: how many of those it records.
    fn replay(
        &mut self,
        site: Site,
        replay: Replay,
        next: &[Instruction],
    ) -> Result<usize, InterpError> {
        let slots = (0..replay.count).map(|k| (replay.index + k) % 32);
        if !replay.load {
            for slot in slots {
                let ins = self.replay[slot]
                    .ok_or_else(|| site.undefined("REPLAY of a slot nothing recorded"))?;
                let recorded = Site::of(site.at, ins);
                self.exec(recorded, Op::decode(recorded, ins)?)?;
            }
            return Ok(0);
        }
        for (k, slot) in slots.enumerate() {
            let &ins = next
                .get(k)
                .ok_or_else(|| site.undefined("REPLAY records past the end of the program"))?;
            self.replay[slot] = Some(ins);
            if replay.exec {
                let recorded = Site::of(site.at + 1 + k, ins);
                self.exec(recorded, Op::decode(recorded, ins)?)?;
            }
        }
        Ok(replay.count)
    }

    fn exec(&mut self, site: Site, op: Op) -> Result<(), InterpError> {
        match op {
            Op::Pass => Ok(()),
            Op::Move(op) => self.exec_move(site, op),
            Op::Float(op) => self.exec_float(site, op),
            Op::Integer(op) => self.exec_integer(site, op),
            Op::Flags(op) => self.exec_flags(site, op),
            Op::Config(op) => self.exec_config(site, op),
            // One that a replay buffer holds.
            Op::Replay(_) => Err(site.unmodelled(site.mnemonic)),
        }
    }

    /// Write a 64-row FP32 tile -- face order, as the unpacker lays it down --
    /// into `Dst` rows `row..row + 64`.
    pub fn put_tile(&mut self, row: usize, datums: &[u32]) {
        assert_eq!(datums.len(), 1024);
        for (i, d) in datums.iter().enumerate() {
            self.dst[row + i / 16][i % 16] = *d;
        }
    }

    /// `Dst` rows `row..row + 64` as a tile's datums, as the packer reads them.
    pub fn tile(&self, row: usize) -> Vec<u32> {
        (0..1024).map(|i| self.dst[row + i / 16][i % 16]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Cond, Format, LoopPolicy, Program};
    use super::*;
    use tt_isa::isa::generated::{encode, ALL};
    use tt_isa::sfpu::LReg;

    fn tiles() -> (Vec<u32>, Vec<u32>) {
        let a = (0..1024).map(|i| (i as f32 - 300.0).to_bits()).collect();
        let b = (0..1024).map(|i| (0.5 * i as f32).to_bits()).collect();
        (a, b)
    }

    fn add_program(policy: LoopPolicy) -> Vec<Instruction> {
        let mut p = Program::with_policy(policy);
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Fp32, o);
            p.load(LReg::L1, Format::Fp32, 64 + o);
            p.add(LReg::L0, LReg::L1, LReg::L2);
            p.store(LReg::L2, Format::Fp32, 128 + o);
        });
        p.finish()
    }

    /// The model's walk covers every datum once, and a replayed loop computes
    /// what its unrolled form does.
    #[test]
    fn a_row_loop_reaches_every_datum_replayed_or_not() {
        let (a, b) = tiles();
        for policy in [LoopPolicy::Replay, LoopPolicy::Unrolled] {
            let mut v = Vector::new();
            v.put_tile(0, &a);
            v.put_tile(64, &b);
            v.run(&add_program(policy)).unwrap();
            let want: Vec<u32> = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (f32::from_bits(*x) + f32::from_bits(*y)).to_bits())
                .collect();
            assert_eq!(v.tile(128), want, "{policy:?}");
            assert_eq!(v.rwc_dst, 0, "the loop leaves the counter cleared");
        }
    }

    /// Conditional execution: a scope's lanes, its complement, and nothing
    /// outside it.
    #[test]
    fn scopes_predicate_lanes() {
        let (a, _) = tiles();
        let mut p = Program::with_policy(LoopPolicy::Unrolled);
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L0, Format::Fp32, o);
            p.if_else(
                Cond::Lt0(LReg::L0),
                |p| p.mov(LReg::ZERO, LReg::L0),
                |p| p.neg(LReg::L0, LReg::L0),
            );
            p.store(LReg::L0, Format::Fp32, 128 + o);
        });
        let mut v = Vector::new();
        v.put_tile(0, &a);
        v.run(&p.finish()).unwrap();
        let want: Vec<u32> = a
            .iter()
            .map(|&x| if (x as i32) < 0 { 0 } else { x ^ 0x8000_0000 })
            .collect();
        assert_eq!(v.tile(128), want);
    }

    /// A program reading a constant another program wrote is refused: the
    /// interpreter starts `LReg[11..15]` unknown, so each program must write
    /// the constants it reads (`tt-metal-comparison.md` G11). Written, it reads back
    /// in every lane, `SFPCONFIG` having taken lanes 0..8's value.
    #[test]
    fn a_constant_is_known_only_to_the_program_that_writes_it() {
        use tt_isa::sfpu::ConfigLReg;
        let mut p = Program::new();
        p.mov(ConfigLReg::L13.lreg(), LReg::L2);
        assert_eq!(
            Vector::new().run(&p.finish()),
            Err(InterpError::Unknown { at: 3, lreg: 13 })
        );
        let mut p = Program::new();
        p.constant(ConfigLReg::L13, 0x4049_0fdb);
        p.mov(ConfigLReg::L13.lreg(), LReg::L2);
        let mut v = Vector::new();
        v.run(&p.finish()).unwrap();
        assert_eq!(v.lreg[2], Some([0x4049_0fdb; 32]));
    }

    #[test]
    fn what_has_no_model_is_refused_by_name() {
        let mut v = Vector::new();
        let p = [encode::sfpcast(1, 2, 1).unwrap()];
        let e = v.run(&p).unwrap_err();
        assert!(e.to_string().contains("SFPCAST"), "{e}");
        let read8 = [encode::sfpmov(8, 0, 0).unwrap()];
        assert_eq!(
            Vector::new().run(&read8),
            Err(InterpError::Unknown { at: 0, lreg: 8 })
        );
    }

    /// A word made by Wormhole's layout of an instruction is another instruction, or other
    /// operands, to this device: refused, not run as its author meant it.
    #[test]
    fn a_wormhole_layout_is_refused() {
        let store = encode::wormhole::sfpstore(0, 3, 1, 0).unwrap();
        let e = Vector::new().run(&[store]).unwrap_err();
        assert!(e.to_string().contains("SFPSTORE in Wormhole"), "{e}");
    }

    /// Every instruction with a `VD` but `SFPCONFIG`, at every `VD` that makes it a write to a
    /// macro's template: refused, whichever test its own page has.
    #[test]
    fn an_instruction_that_loads_a_template_is_refused() {
        let mut refused = 0;
        for def in ALL.iter().filter(|def| {
            def.provenance().is_documented_for_blackhole()
                && !core::ptr::eq(**def, &defs::SFPCONFIG)
        }) {
            let Some(field) = def.field("VD") else {
                continue;
            };
            for vd in 12..16 {
                let ins = Instruction::new(def.skeleton() | field.place(vd), def);
                let e = Vector::new().run(&[ins]).unwrap_err();
                assert!(e.to_string().contains("template load"), "{e}");
            }
            refused += 1;
        }
        assert!(refused > 30, "only {refused} instructions have a VD");
    }

    /// A `Mod1` with a bit its page reserves is refused, one without is not.
    #[test]
    fn a_reserved_modifier_is_refused() {
        for (def, defined) in [
            (&defs::SFPMOV, 0b0011),
            (&defs::SFPMULI, 0b0010),
            (&defs::SFPADDI, 0b0010),
            (&defs::SFPABS, 0b0001),
            (&defs::SFPSETSGN, 0b0001),
            (&defs::SFPEXEXP, 0b1011),
            (&defs::SFPSETEXP, 0b0011),
            (&defs::SFPDIVP2, 0b0001),
            (&defs::SFPEXMAN, 0b0001),
            (&defs::SFPSETMAN, 0b0001),
            (&defs::SFPMUL24, 0b0001),
            (&defs::SFPAND, 0b0001),
            (&defs::SFPOR, 0b0001),
            (&defs::SFPLZ, 0b1110),
            (&defs::SFPENCC, 0b1011),
        ] {
            let field = def.field("Mod1").unwrap();
            for bit in (0..4).map(|k| 1 << k) {
                let ins = Instruction::new(def.skeleton() | field.place(bit), def);
                let ran = Vector::new().run(&[ins]);
                assert_eq!(ran.is_ok(), defined & bit != 0, "{ins:?}: {ran:?}");
            }
        }
        for mod1 in 0..16 {
            let ran = Vector::new().run(&[encode::sfparecip(0, 0, 0, mod1).unwrap()]);
            assert_eq!(ran.is_ok(), mod1 <= 2, "SFPARECIP with Mod1 {mod1}");
        }
    }

    /// `LReg[8..12]` are constants: the pages drop a write to them, which is not an error.
    #[test]
    fn a_write_to_a_constant_register_is_dropped() {
        let mut v = Vector::new();
        v.lreg[1] = Some([7; 32]);
        let before = v.lreg;
        for vd in 8..12 {
            v.run(&[encode::sfpmov(1, vd, 0).unwrap()]).unwrap();
        }
        assert_eq!(v.lreg, before);
    }

    /// A rounding to a narrower float reads neither `Imm5` nor `UseImm5`, and its page promises
    /// nothing where one is set: refused, by whichever drawing of the word.
    #[test]
    fn a_float_rounding_with_a_shift_is_refused() {
        let round = encode::SfpstochrnDi::ZERO.vc(1).vd(2);
        for mod1 in [0, 1] {
            let plain = round.mod1(mod1).encode().unwrap();
            Vector::new().run(&[plain]).unwrap();
            for shifted in [round.mod1(mod1).imm5(1), round.mod1(mod1).use_imm5(1)] {
                let ins = shifted.encode().unwrap();
                for def in [&defs::SFPSTOCHRND, &defs::SFPSTOCHRNDi] {
                    let e = Vector::new()
                        .run(&[Instruction::new(ins.word(), def)])
                        .unwrap_err();
                    assert!(e.to_string().contains("UseImm5"), "{e}");
                }
            }
        }
    }

    /// `SFPSHFT` shifts right by a negative amount, in a register or in its signed immediate; the
    /// most negative one, `-0.0`'s bits, is a shift by 0.
    #[test]
    fn a_negative_shift_goes_right() {
        let x = 0x8040_0000u32;
        let shifted = |amount: u32, ins: Instruction| {
            let mut v = Vector::new();
            v.lreg[1] = Some([amount; 32]);
            v.lreg[2] = Some([x; 32]);
            v.run(&[ins]).unwrap();
            v.lreg[2].unwrap()[0]
        };
        let by_register = encode::sfpshft(0, 1, 2, 0).unwrap();
        assert_eq!(shifted(-3i32 as u32, by_register), x >> 3);
        assert_eq!(shifted(0x8000_0000, by_register), x);
        let minus_3 = -3i32 as u32 & 0xfff;
        let logical = encode::sfpshft(minus_3, 1, 2, 1).unwrap();
        assert_eq!(shifted(0, logical), x >> 3);
        let arithmetic = encode::sfpshft(minus_3, 1, 2, 1 | 2).unwrap();
        assert_eq!(shifted(0, arithmetic), ((x as i32) >> 3) as u32);
    }
}
