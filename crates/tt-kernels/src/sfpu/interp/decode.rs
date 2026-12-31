//! What the interpreter runs: the instructions it has a model for, their operands read out.
//!
//! The table in [`Op::decode`] is the one place that names an instruction or an operand. A name
//! is looked up while this crate compiles ([`field`]), so one the instruction does not have does
//! not build: it can never read as zero.

use tt_isa::isa::generated::defs;
use tt_isa::isa::{Field, Instruction, InstructionDef, Provenance};

use super::config::Config;
use super::flags::Flags;
use super::float::Float;
use super::integer::{Integer, Logic};
use super::moves::{DstAccess, Move};
use super::{InterpError, Site};

/// An instruction with a model, by the group whose file runs it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Op {
    /// For another unit, or for none: no effect on the state modelled here.
    Pass,
    Move(Move),
    Float(Float),
    Integer(Integer),
    Flags(Flags),
    Config(Config),
    Replay(Replay),
}

/// `REPLAY`: `count` instructions recorded into the buffer from slot `index`, or run from it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Replay {
    pub index: usize,
    pub count: usize,
    pub load: bool,
    /// Whether instructions are run while they are recorded.
    pub exec: bool,
}

/// Field `name` of `def`. For constants only: a name `def` does not have stops the build.
const fn field(def: &InstructionDef, name: &str) -> Field {
    let fields = def.fields();
    let mut i = 0;
    while i < fields.len() {
        if same(fields[i].name(), name) {
            return fields[i];
        }
        i += 1;
    }
    panic!("the instruction has no operand of this name")
}

/// `a == b`, which `str` has no `const` form of.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Rows of `INSTRUCTION { its operands } => what they make`, every name the specification's.
macro_rules! decode {
    ($ins:expr; $($def:ident { $($operand:ident)* } => $op:expr;)*) => {{
        let ins: Instruction = $ins;
        $(
            if core::ptr::eq(ins.def(), &defs::$def) {
                $(
                    let $operand =
                        const { field(&defs::$def, stringify!($operand)) }.extract(ins.word());
                )*
                return Ok($op);
            }
        )*
    }};
}

impl Op {
    /// What `ins` is, or the refusal of one that has no model here. A Wormhole layout has none: a
    /// device reads the word by Blackhole's.
    #[allow(non_snake_case)] // The operands keep the specification's names.
    pub(super) fn decode(site: Site, ins: Instruction) -> Result<Op, InterpError> {
        site.no_template_load(ins)?;
        // The two drawings of `SFPSHFT2`, and of `SFP_STOCH_RND`, are one word to a device: only
        // `Mod1` says which is meant. The one read here has every operand of the other.
        if core::ptr::eq(ins.def(), &defs::SFPSHFT2b) {
            return Op::decode(site, Instruction::new(ins.word(), &defs::SFPSHFT2));
        }
        if core::ptr::eq(ins.def(), &defs::SFPSTOCHRND) {
            return Op::decode(site, Instruction::new(ins.word(), &defs::SFPSTOCHRNDi));
        }
        decode! { ins;
            NOP {} => Op::Pass;
            STALLWAIT {} => Op::Pass;
            SEMWAIT {} => Op::Pass;
            SEMPOST {} => Op::Pass;
            SEMGET {} => Op::Pass;
            SFPNOP {} => Op::Pass;
            REPLAY { Index Count Load Exec } => Op::Replay(Replay {
                index: Index as usize,
                count: if Count == 0 { 64 } else { Count as usize },
                load: Load != 0,
                exec: Exec != 0,
            });

            SFPLOAD { VD Mod0 AddrMod Imm10 } =>
                Op::Move(Move::Load(DstAccess {
                    vd: VD,
                    mod0: Mod0,
                    addr_mod: AddrMod,
                    imm10: Imm10,
                }));
            SFPSTORE { VD Mod0 AddrMod Imm10 } =>
                Op::Move(Move::Store(DstAccess {
                    vd: VD,
                    mod0: Mod0,
                    addr_mod: AddrMod,
                    imm10: Imm10,
                }));
            SFPLOADI { VD Mod0 Imm16 } =>
                Op::Move(Move::Immediate { vd: VD, mod0: Mod0, imm16: Imm16 });
            SFPMOV { VC VD Mod1 } =>
                Op::Move(Move::Register { vc: VC, vd: VD, mod1: site.modifier(Mod1, 0b1011)? });
            SFPSHFT2 { VC VD Mod1 } => Op::Move(Move::Lanes { vc: VC, vd: VD, mod1: Mod1 });
            SFPTRANSP {} => Op::Move(Move::Transpose);

            SFPMAD { VA VB VC VD Mod1 } =>
                Op::Float(Float::Mad { va: VA, vb: VB, vc: VC, vd: VD, mod1: Mod1 });
            SFPMUL { VA VB VC VD Mod1 } =>
                Op::Float(Float::Mad { va: VA, vb: VB, vc: VC, vd: VD, mod1: Mod1 });
            SFPADD { VA VB VC VD Mod1 } =>
                Op::Float(Float::Mad { va: VA, vb: VB, vc: VC, vd: VD, mod1: Mod1 });
            SFPMULI { Imm16 VD Mod1 } =>
                Op::Float(Float::MulI { imm16: Imm16, vd: VD, mod1: site.modifier(Mod1, 0b1010)? });
            SFPADDI { Imm16 VD Mod1 } =>
                Op::Float(Float::AddI { imm16: Imm16, vd: VD, mod1: site.modifier(Mod1, 0b1010)? });
            SFPLUT { VD Mod0 } => Op::Float(Float::Lut { vd: VD, mod0: Mod0 });
            SFPLUTFP32 { VD Mod1 } => Op::Float(Float::LutFp32 { vd: VD, mod1: Mod1 });
            SFPARECIP { VB VC VD Mod1 } =>
                Op::Float(Float::Arecip { vb: VB, vc: VC, vd: VD, mod1: Mod1 });
            SFPSTOCHRNDi { RoundingMode Imm5 VC VD UseImm5 Mod1 } =>
                Op::Float(Float::Round {
                    rounding: RoundingMode,
                    shifts: Imm5 != 0 || UseImm5 != 0,
                    vc: VC,
                    vd: VD,
                    mod1: Mod1,
                });
            SFPCAST { VC VD Mod1 } => Op::Float(Float::Cast { vc: VC, vd: VD, mod1: Mod1 });
            SFPABS { VC VD Mod1 } =>
                Op::Float(Float::Abs { vc: VC, vd: VD, mod1: site.modifier(Mod1, 0b0001)? });
            SFPSETSGN { Imm1 VC VD Mod1 } =>
                Op::Float(Float::SetSign {
                    imm1: Imm1,
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b0001)?,
                });
            SFPEXEXP { VC VD Mod1 } =>
                Op::Float(Float::Exponent { vc: VC, vd: VD, mod1: site.modifier(Mod1, 0b1011)? });
            SFPSETEXP { Imm8 VC VD Mod1 } =>
                Op::Float(Float::SetExponent {
                    imm8: Imm8,
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b0011)?,
                });
            SFPDIVP2 { Imm8 VC VD Mod1 } =>
                Op::Float(Float::ScaleExponent {
                    imm8: Imm8,
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b0001)?,
                });
            SFPEXMAN { VC VD Mod1 } =>
                Op::Float(Float::Mantissa { vc: VC, vd: VD, mod1: site.modifier(Mod1, 0b0001)? });
            SFPSETMAN { Imm12 VC VD Mod1 } =>
                Op::Float(Float::SetMantissa {
                    imm12: Imm12,
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b0001)?,
                });

            SFPIADD { Imm12 VC VD Mod1 } =>
                Op::Integer(Integer::Add { imm12: Imm12, vc: VC, vd: VD, mod1: Mod1 });
            SFPMUL24 { VA VB VC VD Mod1 } =>
                Op::Integer(Integer::Mul24 {
                    va: VA,
                    vb: VB,
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b1101)?,
                });
            SFPSHFT { Imm12 VC VD Mod1 } =>
                Op::Integer(Integer::Shift { imm12: Imm12, vc: VC, vd: VD, mod1: Mod1 });
            SFPAND { VB VC VD Mod1 } =>
                Op::Integer(Integer::Logic {
                    of: Logic::And,
                    a: if site.modifier(Mod1, 0b0001)? & 1 != 0 { VB } else { VD },
                    b: VC,
                    vd: VD,
                });
            SFPOR { VB VC VD Mod1 } =>
                Op::Integer(Integer::Logic {
                    of: Logic::Or,
                    a: if site.modifier(Mod1, 0b0001)? & 1 != 0 { VB } else { VD },
                    b: VC,
                    vd: VD,
                });
            SFPXOR { VC VD } =>
                Op::Integer(Integer::Logic { of: Logic::Xor, a: VC, b: VD, vd: VD });
            SFPNOT { VC VD } => Op::Integer(Integer::Not { vc: VC, vd: VD });
            SFPLZ { VC VD Mod1 } =>
                Op::Integer(Integer::LeadingZeros {
                    vc: VC,
                    vd: VD,
                    mod1: site.modifier(Mod1, 0b1110)?,
                });

            SFPSETCC { Imm1 VC Mod1 } => Op::Flags(Flags::Set { imm1: Imm1, vc: VC, mod1: Mod1 });
            SFPGT { VC VD Mod1 } =>
                Op::Flags(Flags::Compare { greater: true, vc: VC, vd: VD, mod1: Mod1 });
            SFPLE { VC VD Mod1 } =>
                Op::Flags(Flags::Compare { greater: false, vc: VC, vd: VD, mod1: Mod1 });
            SFPSWAP { VC VD Mod1 } => Op::Flags(Flags::Swap { vc: VC, vd: VD, mod1: Mod1 });
            SFPENCC { Imm2 Mod1 } =>
                Op::Flags(Flags::Enable { imm2: Imm2, mod1: site.modifier(Mod1, 0b1011)? });
            SFPPUSHC { Mod1 } => Op::Flags(Flags::Push { mod1: Mod1 });
            SFPPOPC { Mod1 } => Op::Flags(Flags::Pop { mod1: Mod1 });
            SFPCOMPC {} => Op::Flags(Flags::Complement);

            SFPCONFIG { Imm16 VD Mod1 } =>
                Op::Config(Config::Constant { imm16: Imm16, vd: VD, mod1: Mod1 });
            SETC16 { CfgIndex NewValue } =>
                Op::Config(Config::AddrMod { index: CfgIndex, value: NewValue });
            SETRWC {
                FlipSrcB FlipSrcA DstCtoCr DstCr SrcBCr SrcACr DstVal SrcBVal SrcAVal Fidelity
                Dst SrcB SrcA
            } => Op::Config(Config::Counters {
                clears_dst: Dst != 0,
                other: [
                    FlipSrcB, FlipSrcA, DstCtoCr, DstCr, SrcBCr, SrcACr, DstVal, SrcBVal, SrcAVal,
                    Fidelity, SrcB, SrcA,
                ]
                .iter()
                .any(|&field| field != 0),
            });
        }
        Err(match ins.def().provenance() {
            Provenance::SupersededOnBlackhole { .. } => {
                site.unmodelled(format!("{} in Wormhole's layout", site.mnemonic))
            }
            _ => site.unmodelled(site.mnemonic),
        })
    }
}
