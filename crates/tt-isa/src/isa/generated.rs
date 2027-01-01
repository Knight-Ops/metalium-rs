//! The Tensix instruction set, generated from `Diagrams/Src/Bits32.py`.
//!
//! **Do not edit.** Regenerate with `cargo xtask gen-isa`; CI checks that this
//! file matches the specification revision pinned in `PINS.toml`.
//!
//! Source: tt-isa-documentation `9471ccb11ff2f86965ea88cc9ea4aa0da29690bd`,
//! 166 instruction encodings and 19 datum layouts, each
//! cross-checked against the `TT_*(…)` syntax block on the page that embeds
//! its diagram — an independently written description of the same bits.
//!
//! Provenance: 35 documented for Blackhole and not Wormhole, 113 documented for
//! both, 28 superseded on Blackhole, 4 drawn for Wormhole alone and therefore
//! **`UNVERIFIED`**, and 2 **`MEASURED`** on ttsim or silicon where the
//! specification draws only Wormhole's layout (`xtask/src/gen_isa/Bits32_BH.py`).
//! 19 of the documented ones were measured on Blackhole first, and the drawing is
//! held to it (`xtask/src/gen_isa/measured.rs`, `CORROBORATED`). Encodings of
//! Quasar alone are left out.
//!
//! Names are the `Bits32.py` diagram keys, so a name in the specification can
//! be found here without translation — except that a Blackhole-specific form
//! drops its `_BH` suffix and the Wormhole form it replaces moves into the
//! `wormhole` submodule, so the plain name is always the one to use here.
//! Names keep the specification's spelling, so a name in the documentation can
//! be searched for here without translation. That is why this module allows
//! globals that are not upper case.
#![allow(non_upper_case_globals)]
#![allow(clippy::unreadable_literal)]

use super::{Bits, DatumLayout, EncodeError, Field, Instruction, InstructionDef, Provenance};

/// Every instruction encoding, by name. Blackhole's form takes the plain
/// name; the Wormhole form it supersedes is under [`defs::wormhole`].
pub mod defs {
    use super::*;

    /// `ATCAS`. `TensixTile/TensixCoprocessor/ATCAS.md`, documented for Wormhole and Blackhole alike.
    pub static ATCAS: InstructionDef = InstructionDef::new(
        "ATCAS",
        "ATCAS",
        0x64,
        &[
            Field::new("SetVal", 18, 4, false, None),
            Field::new("CmpVal", 14, 4, false, None),
            Field::new("Ofs", 12, 2, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[],
        0x00c00fc0,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATCAS.md",
    );

    /// `ATSWAP`. `TensixTile/TensixCoprocessor/ATSWAP.md`, documented for Wormhole and Blackhole alike.
    pub static ATSWAP: InstructionDef = InstructionDef::new(
        "ATSWAP",
        "ATSWAP",
        0x63,
        &[
            Field::new("SingleDataReg", 22, 1, false, None),
            Field::new("Mask", 14, 8, false, None),
            Field::new("DataReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[],
        0x00803000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATSWAP.md",
    );

    /// `RMWCIB0`. `TensixTile/TensixCoprocessor/RMWCIB.md`, documented for Wormhole and Blackhole alike.
    pub static RMWCIB0: InstructionDef = InstructionDef::new(
        "RMWCIB0",
        "RMWCIB0",
        0xb3,
        &[
            Field::new("Mask", 16, 8, false, None),
            Field::new("NewValue", 8, 8, false, None),
            Field::new("Index4", 0, 8, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RMWCIB.md",
    );

    /// `RMWCIB1`. `TensixTile/TensixCoprocessor/RMWCIB.md`, documented for Wormhole and Blackhole alike.
    pub static RMWCIB1: InstructionDef = InstructionDef::new(
        "RMWCIB1",
        "RMWCIB1",
        0xb4,
        &[
            Field::new("Mask", 16, 8, false, None),
            Field::new("NewValue", 8, 8, false, None),
            Field::new("Index4", 0, 8, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RMWCIB.md",
    );

    /// `RMWCIB2`. `TensixTile/TensixCoprocessor/RMWCIB.md`, documented for Wormhole and Blackhole alike.
    pub static RMWCIB2: InstructionDef = InstructionDef::new(
        "RMWCIB2",
        "RMWCIB2",
        0xb5,
        &[
            Field::new("Mask", 16, 8, false, None),
            Field::new("NewValue", 8, 8, false, None),
            Field::new("Index4", 0, 8, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RMWCIB.md",
    );

    /// `RMWCIB3`. `TensixTile/TensixCoprocessor/RMWCIB.md`, documented for Wormhole and Blackhole alike.
    pub static RMWCIB3: InstructionDef = InstructionDef::new(
        "RMWCIB3",
        "RMWCIB3",
        0xb6,
        &[
            Field::new("Mask", 16, 8, false, None),
            Field::new("NewValue", 8, 8, false, None),
            Field::new("Index4", 0, 8, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RMWCIB.md",
    );

    /// `SETDMAREG_Immediate`. `TensixTile/TensixCoprocessor/SETDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SETDMAREG_Immediate: InstructionDef = InstructionDef::new(
        "SETDMAREG_Immediate",
        "SETDMAREG",
        0x45,
        &[
            Field::new("NewValue", 8, 16, false, None),
            Field::new("ResultHalfReg", 0, 7, false, None),
        ],
        &[(Field::new("", 7, 1, false, None), 0)],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETDMAREG.md",
    );

    /// `SETDMAREG_Special`. `TensixTile/TensixCoprocessor/SETDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SETDMAREG_Special: InstructionDef = InstructionDef::new(
        "SETDMAREG_Special",
        "SETDMAREG",
        0x45,
        &[
            Field::new("ResultSize", 22, 2, false, None),
            Field::new("WhichPackers", 15, 4, false, None),
            Field::new("InputSource", 11, 4, false, None),
            Field::new("InputHalfReg", 8, 3, false, None),
            Field::new("ResultHalfReg", 0, 7, false, None),
        ],
        &[(Field::new("", 7, 1, false, None), 1)],
        0x00380000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETDMAREG.md",
    );

    /// `STALLWAIT_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/STALLWAIT.md`.
    pub static STALLWAIT: InstructionDef = InstructionDef::new(
        "STALLWAIT_BH",
        "STALLWAIT",
        0xa2,
        &[
            Field::new("BlockMask", 15, 9, false, None),
            Field::new("ConditionMask", 0, 13, false, None),
        ],
        &[],
        0x00006000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/STALLWAIT.md",
    );

    /// `SEMWAIT`. `TensixTile/TensixCoprocessor/SEMWAIT.md`, documented for Wormhole and Blackhole alike.
    pub static SEMWAIT: InstructionDef = InstructionDef::new(
        "SEMWAIT",
        "SEMWAIT",
        0xa6,
        &[
            Field::new("BlockMask", 15, 9, false, None),
            Field::new("SemaphoreMask", 2, 8, false, None),
            Field::new("ConditionMask", 0, 2, false, None),
        ],
        &[],
        0x00007c00,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SEMWAIT.md",
    );

    /// `STREAMWAIT`. Documented for Blackhole in `TensixTile/TensixCoprocessor/STREAMWAIT.md`.
    pub static STREAMWAIT: InstructionDef = InstructionDef::new(
        "STREAMWAIT",
        "STREAMWAIT",
        0xa7,
        &[
            Field::new("BlockMask", 15, 9, false, None),
            Field::new("TargetValueLo", 4, 10, false, None),
            Field::new("ConditionIndex", 3, 1, false, None),
            Field::new("StreamSelect", 0, 2, false, None),
        ],
        &[],
        0x00004004,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/STREAMWAIT.md",
    );

    /// `REPLAY`. `TensixTile/TensixCoprocessor/REPLAY.md`, documented for Wormhole and Blackhole alike.
    pub static REPLAY: InstructionDef = InstructionDef::new(
        "REPLAY",
        "REPLAY",
        0x04,
        &[
            Field::new("Index", 14, 5, false, None),
            Field::new("Count", 4, 6, false, None),
            Field::new("Exec", 1, 1, false, None),
            Field::new("Load", 0, 1, false, None),
        ],
        &[],
        0x00f83c0c,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/REPLAY.md",
    );

    /// `PACR_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/PACR.md`.
    pub static PACR: InstructionDef = InstructionDef::new(
        "PACR_BH",
        "PACR",
        0x41,
        &[
            Field::new("CfgContext", 21, 2, false, None),
            Field::new("RowPadZero", 18, 3, false, None),
            Field::new("DstAccessMode", 17, 1, false, None),
            Field::new("AddrMod", 15, 2, false, None),
            Field::new("AddrCntContext", 13, 2, false, None),
            Field::new("ZeroWrite", 12, 1, false, None),
            Field::new("ReadIntfSel", 8, 4, false, None),
            Field::new("OvrdThreadId", 7, 1, false, None),
            Field::new("Concat", 4, 1, false, None),
            Field::new("CtxtCtrl", 2, 2, false, None),
            Field::new("Flush", 1, 1, false, None),
            Field::new("Last", 0, 1, false, None),
        ],
        &[
            (Field::new("", 5, 2, false, None), 0),
            (Field::new("", 23, 1, false, None), 0),
        ],
        0x00000000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/PACR.md",
    );

    /// `PACR_SETREG`. `TensixTile/TensixCoprocessor/PACR_SETREG.md`, documented for Wormhole and Blackhole alike.
    pub static PACR_SETREG: InstructionDef = InstructionDef::new(
        "PACR_SETREG",
        "PACR_SETREG",
        0x4a,
        &[
            Field::new("AddrSel", 22, 1, false, None),
            Field::new("Value10", 12, 10, false, None),
            Field::new("AddrMid", 2, 6, false, None),
        ],
        &[
            (Field::new("", 1, 1, false, None), 1),
            (Field::new("", 8, 4, false, None), 15),
            (Field::new("", 23, 1, false, None), 1),
        ],
        0x00000001,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/PACR_SETREG.md",
    );

    /// `SFPSHFT2`. `TensixTile/TensixCoprocessor/SFPSHFT2.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSHFT2: InstructionDef = InstructionDef::new(
        "SFPSHFT2",
        "SFPSHFT2",
        0x94,
        &[
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ff0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSHFT2.md",
    );

    /// `SFPSHFT2b`. `TensixTile/TensixCoprocessor/SFPSHFT2.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSHFT2b: InstructionDef = InstructionDef::new(
        "SFPSHFT2b",
        "SFPSHFT2",
        0x94,
        &[
            Field::new("Imm12", 12, 12, true, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000f00,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSHFT2.md",
    );

    /// `SFPLUTFP32_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPLUTFP32.md`.
    pub static SFPLUTFP32: InstructionDef = InstructionDef::new(
        "SFPLUTFP32_BH",
        "SFPLUTFP32",
        0x95,
        &[
            Field::new("Mod1Mirror", 16, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f0ff00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPLUTFP32.md",
    );

    /// `REG2FLOP_Configuration`. `TensixTile/TensixCoprocessor/REG2FLOP.md`, documented for Wormhole and Blackhole alike.
    pub static REG2FLOP_Configuration: InstructionDef = InstructionDef::new(
        "REG2FLOP_Configuration",
        "REG2FLOP",
        0x48,
        &[
            Field::new("SizeSel", 22, 2, false, None),
            Field::new("ThConCfgIndex", 6, 7, false, None),
            Field::new("InputReg", 0, 6, false, None),
        ],
        &[(Field::new("", 20, 2, false, None), 0)],
        0x000fe000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/REG2FLOP.md",
    );

    /// `REG2FLOP_ADC`. `TensixTile/TensixCoprocessor/REG2FLOP.md`, documented for Wormhole and Blackhole alike.
    pub static REG2FLOP_ADC: InstructionDef = InstructionDef::new(
        "REG2FLOP_ADC",
        "REG2FLOP",
        0x48,
        &[
            Field::new("SizeSel", 22, 2, false, None),
            Field::new("OverrideThread", 20, 1, false, None),
            Field::new("Shift8", 18, 2, false, None),
            Field::new("ThreadSel", 16, 2, false, None),
            Field::new("Channel", 11, 1, false, None),
            Field::new("ADCSel", 9, 2, false, None),
            Field::new("Cr", 8, 1, false, None),
            Field::new("XYZW", 6, 2, false, None),
            Field::new("InputReg", 0, 6, false, None),
        ],
        &[(Field::new("", 21, 1, false, None), 1)],
        0x0000f000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/REG2FLOP.md",
    );

    /// `XMOV`. `TensixTile/TensixCoprocessor/XMOV.md`, documented for Wormhole and Blackhole alike.
    pub static XMOV: InstructionDef = InstructionDef::new(
        "XMOV",
        "XMOV",
        0x40,
        &[],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x007fffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/XMOV.md",
    );

    /// `WRCFG`. `TensixTile/TensixCoprocessor/WRCFG.md`, documented for Wormhole and Blackhole alike.
    pub static WRCFG: InstructionDef = InstructionDef::new(
        "WRCFG",
        "WRCFG",
        0xb0,
        &[
            Field::new("InputReg", 16, 6, false, None),
            Field::new("Is128Bit", 15, 1, false, None),
            Field::new("CfgIndex", 0, 11, false, None),
        ],
        &[],
        0x00c07800,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/WRCFG.md",
    );

    /// `RDCFG`. `TensixTile/TensixCoprocessor/RDCFG.md`, documented for Wormhole and Blackhole alike.
    pub static RDCFG: InstructionDef = InstructionDef::new(
        "RDCFG",
        "RDCFG",
        0xb1,
        &[
            Field::new("ResultReg", 16, 6, false, None),
            Field::new("CfgIndex", 0, 11, false, None),
        ],
        &[],
        0x00c0f800,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RDCFG.md",
    );

    /// `SETC16`. `TensixTile/TensixCoprocessor/SETC16.md`, documented for Wormhole and Blackhole alike.
    pub static SETC16: InstructionDef = InstructionDef::new(
        "SETC16",
        "SETC16",
        0xb2,
        &[
            Field::new("CfgIndex", 16, 8, false, None),
            Field::new("NewValue", 0, 16, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETC16.md",
    );

    /// `STREAMWRCFG`. Documented for Blackhole in `TensixTile/TensixCoprocessor/STREAMWRCFG.md`.
    pub static STREAMWRCFG: InstructionDef = InstructionDef::new(
        "STREAMWRCFG",
        "STREAMWRCFG",
        0xb7,
        &[
            Field::new("StreamSelect", 21, 2, false, None),
            Field::new("RegIndex", 11, 10, false, None),
            Field::new("CfgIndex", 0, 11, false, None),
        ],
        &[],
        0x00800000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/STREAMWRCFG.md",
    );

    /// `CFGSHIFTMASK`. Documented for Blackhole in `TensixTile/TensixCoprocessor/CFGSHIFTMASK.md`.
    pub static CFGSHIFTMASK: InstructionDef = InstructionDef::new(
        "CFGSHIFTMASK",
        "CFGSHIFTMASK",
        0xb8,
        &[
            Field::new("MaskMode", 23, 1, false, None),
            Field::new("AluMode", 20, 3, false, None),
            Field::new("MaskWidth", 15, 5, false, None),
            Field::new("RotateAmt", 10, 5, false, None),
            Field::new("ScratchIndex", 8, 2, false, None),
            Field::new("CfgIndex", 0, 8, false, None),
        ],
        &[],
        0x00000000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/CFGSHIFTMASK.md",
    );

    /// `SETADC`. `TensixTile/TensixCoprocessor/SETADC.md`, documented for Wormhole and Blackhole alike.
    pub static SETADC: InstructionDef = InstructionDef::new(
        "SETADC",
        "SETADC",
        0x50,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("Channel", 20, 1, false, None),
            Field::new("XYZW", 18, 2, false, None),
            Field::new("NewValue", 0, 18, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETADC.md",
    );

    /// `SETADCXY`. `TensixTile/TensixCoprocessor/SETADCXY.md`, documented for Wormhole and Blackhole alike.
    pub static SETADCXY: InstructionDef = InstructionDef::new(
        "SETADCXY",
        "SETADCXY",
        0x51,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("Y1Val", 15, 3, false, None),
            Field::new("X1Val", 12, 3, false, None),
            Field::new("Y0Val", 9, 3, false, None),
            Field::new("X0Val", 6, 3, false, None),
            Field::new("Y1", 3, 1, false, None),
            Field::new("X1", 2, 1, false, None),
            Field::new("Y0", 1, 1, false, None),
            Field::new("X0", 0, 1, false, None),
        ],
        &[],
        0x00100030,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETADCXY.md",
    );

    /// `INCADCXY`. `TensixTile/TensixCoprocessor/INCADCXY.md`, documented for Wormhole and Blackhole alike.
    pub static INCADCXY: InstructionDef = InstructionDef::new(
        "INCADCXY",
        "INCADCXY",
        0x52,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("Y1Inc", 15, 3, false, None),
            Field::new("X1Inc", 12, 3, false, None),
            Field::new("Y0Inc", 9, 3, false, None),
            Field::new("X0Inc", 6, 3, false, None),
        ],
        &[],
        0x0010003f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/INCADCXY.md",
    );

    /// `ADDRCRXY`. `TensixTile/TensixCoprocessor/ADDRCRXY.md`, documented for Wormhole and Blackhole alike.
    pub static ADDRCRXY: InstructionDef = InstructionDef::new(
        "ADDRCRXY",
        "ADDRCRXY",
        0x53,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("Y1Inc", 15, 3, false, None),
            Field::new("X1Inc", 12, 3, false, None),
            Field::new("Y0Inc", 9, 3, false, None),
            Field::new("X0Inc", 6, 3, false, None),
            Field::new("Y1", 3, 1, false, None),
            Field::new("X1", 2, 1, false, None),
            Field::new("Y0", 1, 1, false, None),
            Field::new("X0", 0, 1, false, None),
        ],
        &[],
        0x00100030,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ADDRCRXY.md",
    );

    /// `SETADCZW`. `TensixTile/TensixCoprocessor/SETADCZW.md`, documented for Wormhole and Blackhole alike.
    pub static SETADCZW: InstructionDef = InstructionDef::new(
        "SETADCZW",
        "SETADCZW",
        0x54,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("W1Val", 15, 3, false, None),
            Field::new("Z1Val", 12, 3, false, None),
            Field::new("W0Val", 9, 3, false, None),
            Field::new("Z0Val", 6, 3, false, None),
            Field::new("W1", 3, 1, false, None),
            Field::new("Z1", 2, 1, false, None),
            Field::new("W0", 1, 1, false, None),
            Field::new("Z0", 0, 1, false, None),
        ],
        &[],
        0x00100030,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETADCZW.md",
    );

    /// `RESOURCEDECL`. `TensixTile/TensixCoprocessor/RESOURCEDECL.md`, documented for Wormhole and Blackhole alike.
    pub static RESOURCEDECL: InstructionDef = InstructionDef::new(
        "RESOURCEDECL",
        "RESOURCEDECL",
        0x05,
        &[
            Field::new("LingerTime", 15, 4, false, None),
            Field::new("Resources", 5, 10, false, None),
            Field::new("OpClass", 0, 5, false, None),
        ],
        &[],
        0x00f80000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/RESOURCEDECL.md",
    );

    /// `INCADCZW`. `TensixTile/TensixCoprocessor/INCADCZW.md`, documented for Wormhole and Blackhole alike.
    pub static INCADCZW: InstructionDef = InstructionDef::new(
        "INCADCZW",
        "INCADCZW",
        0x55,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("W1Inc", 15, 3, false, None),
            Field::new("Z1Inc", 12, 3, false, None),
            Field::new("W0Inc", 9, 3, false, None),
            Field::new("Z0Inc", 6, 3, false, None),
        ],
        &[],
        0x0010003f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/INCADCZW.md",
    );

    /// `ADDRCRZW`. `TensixTile/TensixCoprocessor/ADDRCRZW.md`, documented for Wormhole and Blackhole alike.
    pub static ADDRCRZW: InstructionDef = InstructionDef::new(
        "ADDRCRZW",
        "ADDRCRZW",
        0x56,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("ThreadOverride", 18, 2, false, None),
            Field::new("W1Inc", 15, 3, false, None),
            Field::new("Z1Inc", 12, 3, false, None),
            Field::new("W0Inc", 9, 3, false, None),
            Field::new("Z0Inc", 6, 3, false, None),
            Field::new("W1", 3, 1, false, None),
            Field::new("Z1", 2, 1, false, None),
            Field::new("W0", 1, 1, false, None),
            Field::new("Z0", 0, 1, false, None),
        ],
        &[],
        0x00100030,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ADDRCRZW.md",
    );

    /// `SETADCXX`. `TensixTile/TensixCoprocessor/SETADCXX.md`, documented for Wormhole and Blackhole alike.
    pub static SETADCXX: InstructionDef = InstructionDef::new(
        "SETADCXX",
        "SETADCXX",
        0x5e,
        &[
            Field::new("PK", 23, 1, false, None),
            Field::new("U1", 22, 1, false, None),
            Field::new("U0", 21, 1, false, None),
            Field::new("X1Val", 10, 10, false, None),
            Field::new("X0Val", 0, 10, false, None),
        ],
        &[],
        0x00100000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETADCXX.md",
    );

    /// `NOP`. `TensixTile/TensixCoprocessor/NOP.md`, documented for Wormhole and Blackhole alike.
    pub static NOP: InstructionDef = InstructionDef::new(
        "NOP",
        "NOP",
        0x02,
        &[],
        &[],
        0x00ffffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/NOP.md",
    );

    /// `SEMINIT`. `TensixTile/TensixCoprocessor/SEMINIT.md`, documented for Wormhole and Blackhole alike.
    pub static SEMINIT: InstructionDef = InstructionDef::new(
        "SEMINIT",
        "SEMINIT",
        0xa3,
        &[
            Field::new("NewMax", 20, 4, false, None),
            Field::new("NewValue", 16, 4, false, None),
            Field::new("SemaphoreMask", 2, 8, false, None),
        ],
        &[],
        0x0000fc03,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SEMINIT.md",
    );

    /// `SEMPOST`. `TensixTile/TensixCoprocessor/SEMPOST.md`, documented for Wormhole and Blackhole alike.
    pub static SEMPOST: InstructionDef = InstructionDef::new(
        "SEMPOST",
        "SEMPOST",
        0xa4,
        &[Field::new("SemaphoreMask", 2, 8, false, None)],
        &[],
        0x00fffc03,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SEMPOST.md",
    );

    /// `SEMGET`. `TensixTile/TensixCoprocessor/SEMGET.md`, documented for Wormhole and Blackhole alike.
    pub static SEMGET: InstructionDef = InstructionDef::new(
        "SEMGET",
        "SEMGET",
        0xa5,
        &[Field::new("SemaphoreMask", 2, 8, false, None)],
        &[],
        0x00fffc03,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SEMGET.md",
    );

    /// `SETDVALID`. `TensixTile/TensixCoprocessor/SETDVALID.md`, documented for Wormhole and Blackhole alike.
    pub static SETDVALID: InstructionDef = InstructionDef::new(
        "SETDVALID",
        "SETDVALID",
        0x57,
        &[
            Field::new("FlipSrcB", 1, 1, false, None),
            Field::new("FlipSrcA", 0, 1, false, None),
        ],
        &[],
        0x00fffffc,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETDVALID.md",
    );

    /// `GATESRCRST`. `TensixTile/TensixCoprocessor/GATESRCRST.md`, documented for Wormhole and Blackhole alike.
    pub static GATESRCRST: InstructionDef = InstructionDef::new(
        "GATESRCRST",
        "GATESRCRST",
        0x35,
        &[Field::new("InvalidateSrcBCache", 1, 1, false, None)],
        &[],
        0x00fffffd,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/GATESRCRST.md",
    );

    /// `MOVD2A_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVD2A.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVD2A: InstructionDef = InstructionDef::new(
        "MOVD2A_BH",
        "MOVD2A",
        0x08,
        &[
            Field::new("UseDst32bLo", 23, 1, false, None),
            Field::new("SrcRow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move4Rows", 13, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVD2A.md",
    );

    /// `MOVD2B_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVD2B.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVD2B: InstructionDef = InstructionDef::new(
        "MOVD2B_BH",
        "MOVD2B",
        0x0a,
        &[
            Field::new("UseDst32bLo", 23, 1, false, None),
            Field::new("SrcRow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move4Rows", 13, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVD2B.md",
    );

    /// `MOVB2A_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVB2A.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::mov_to_src_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVB2A: InstructionDef = InstructionDef::new(
        "MOVB2A_BH",
        "MOVB2A",
        0x0b,
        &[
            Field::new("SrcARow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move4Rows", 13, 1, false, None),
            Field::new("SrcBRow", 0, 6, false, None),
        ],
        &[],
        0x00801fc0,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVB2A.md",
    );

    /// `MOVDBGA2D_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVDBGA2D.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVDBGA2D: InstructionDef = InstructionDef::new(
        "MOVDBGA2D_BH",
        "MOVDBGA2D",
        0x09,
        &[
            Field::new("UseDst32bLo", 23, 1, false, None),
            Field::new("SrcRow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move8Rows", 13, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVDBGA2D.md",
    );

    /// `ZEROSRC`. `TensixTile/TensixCoprocessor/ZEROSRC.md`, documented for Wormhole and Blackhole alike.
    pub static ZEROSRC: InstructionDef = InstructionDef::new(
        "ZEROSRC",
        "ZEROSRC",
        0x11,
        &[
            Field::new("NegativeInfSrcA", 4, 1, false, None),
            Field::new("SingleBankMatrixUnit", 3, 1, false, None),
            Field::new("BothBanks", 2, 1, false, None),
            Field::new("ClearSrcB", 1, 1, false, None),
            Field::new("ClearSrcA", 0, 1, false, None),
        ],
        &[],
        0x00ffffe0,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ZEROSRC.md",
    );

    /// `MOVA2D_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVA2D.md`. Measured the same on Blackhole by `crates/tt-tests/tests/probe_src.rs::mov_to_dst_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVA2D: InstructionDef = InstructionDef::new(
        "MOVA2D_BH",
        "MOVA2D",
        0x12,
        &[
            Field::new("UseDst32bLo", 23, 1, false, None),
            Field::new("SrcRow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move8Rows", 13, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVA2D.md",
    );

    /// `MOVB2D_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MOVB2D.md`. Measured the same on Blackhole by `crates/tt-tests/tests/probe_src.rs::movb2d_move4_rows_is_bit_13_on_blackhole, crates/tt-tests/tests/probe_src.rs::mov_to_dst_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MOVB2D: InstructionDef = InstructionDef::new(
        "MOVB2D_BH",
        "MOVB2D",
        0x13,
        &[
            Field::new("UseDst32bLo", 23, 1, false, None),
            Field::new("SrcRow", 17, 6, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Move4Rows", 13, 1, false, None),
            Field::new("Broadcast1RowTo8", 12, 1, false, None),
            Field::new("BroadcastCol0", 11, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00000400,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MOVB2D.md",
    );

    /// `ELWMUL_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/ELWMUL.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole, crates/tt-tests/tests/matmul/step9_matmul.rs::elw_broadcast_assignment_and_destination_fields, crates/tt-tests/tests/matmul/step90_matrix_eltwise.rs::resident_matrix_arithmetic_and_rhs_broadcasts`.
    pub static ELWMUL: InstructionDef = InstructionDef::new(
        "ELWMUL_BH",
        "ELWMUL",
        0x27,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("BroadcastSrcBRow", 20, 1, false, None),
            Field::new("BroadcastSrcBCol0", 19, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00263c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/ELWMUL.md",
    );

    /// `ELWADD_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/ELWADD.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole, crates/tt-tests/tests/matmul/step9_matmul.rs::elw_broadcast_assignment_and_destination_fields, crates/tt-tests/tests/matmul/step90_matrix_eltwise.rs::resident_matrix_arithmetic_and_rhs_broadcasts`.
    pub static ELWADD: InstructionDef = InstructionDef::new(
        "ELWADD_BH",
        "ELWADD",
        0x28,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("AddDst", 21, 1, false, None),
            Field::new("BroadcastSrcBRow", 20, 1, false, None),
            Field::new("BroadcastSrcBCol0", 19, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00063c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/ELWADD.md",
    );

    /// `ELWSUB_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/ELWSUB.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole, crates/tt-tests/tests/matmul/step9_matmul.rs::elw_broadcast_assignment_and_destination_fields, crates/tt-tests/tests/matmul/step90_matrix_eltwise.rs::resident_matrix_arithmetic_and_rhs_broadcasts`.
    pub static ELWSUB: InstructionDef = InstructionDef::new(
        "ELWSUB_BH",
        "ELWSUB",
        0x30,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("AddDst", 21, 1, false, None),
            Field::new("BroadcastSrcBRow", 20, 1, false, None),
            Field::new("BroadcastSrcBCol0", 19, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00063c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/ELWSUB.md",
    );

    /// `GMPOOL_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/GMPOOL.md`. Measured the same on Blackhole by `crates/tt-tests/tests/tensor_ops/step75_fpu_pooling.rs::matrix_pooling_uses_explicit_weights_and_releases_banks`.
    pub static GMPOOL: InstructionDef = InstructionDef::new(
        "GMPOOL_BH",
        "GMPOOL",
        0x33,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("AddrMod", 15, 3, false, None),
            Field::new("ArgMax", 14, 1, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[(Field::new("", 19, 1, false, None), 1)],
        0x00343c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/GMPOOL.md",
    );

    /// `ZEROACC_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/ZEROACC.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::zeroacc_addr_mod_and_use_dst32b_on_blackhole`. The encoder does not offer `Revert`: it marks rows as defined in one mode, which nothing here uses, and every other use is `NonContractualBehavior`.
    pub static ZEROACC: InstructionDef = InstructionDef::new(
        "ZEROACC_BH",
        "ZEROACC",
        0x10,
        &[
            Field::new("Mode", 19, 3, false, None),
            Field::new("UseDst32b", 18, 1, false, None),
            Field::new("Revert", 17, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("Imm10", 0, 10, false, None),
        ],
        &[],
        0x00c03c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/ZEROACC.md",
    );

    /// `TRNSPSRCB`. `TensixTile/TensixCoprocessor/TRNSPSRCB.md`, documented for Wormhole and Blackhole alike.
    pub static TRNSPSRCB: InstructionDef = InstructionDef::new(
        "TRNSPSRCB",
        "TRNSPSRCB",
        0x16,
        &[],
        &[],
        0x00ffffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/TRNSPSRCB.md",
    );

    /// `SHIFTXA`. `TensixTile/TensixCoprocessor/SHIFTXA.md`, documented for Wormhole and Blackhole alike.
    pub static SHIFTXA: InstructionDef = InstructionDef::new(
        "SHIFTXA",
        "SHIFTXA",
        0x17,
        &[Field::new("Direction", 0, 2, false, None)],
        &[],
        0x00fffffc,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SHIFTXA.md",
    );

    /// `SHIFTXB_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SHIFTXB.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::shiftxb_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static SHIFTXB: InstructionDef = InstructionDef::new(
        "SHIFTXB_BH",
        "SHIFTXB",
        0x18,
        &[
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("ShiftInZero", 10, 1, false, None),
            Field::new("SrcRow", 0, 6, false, None),
        ],
        &[],
        0x00fe3bc0,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SHIFTXB.md",
    );

    /// `CLREXPHIST`. `TensixTile/TensixCoprocessor/CLREXPHIST.md`, documented for Wormhole and Blackhole alike.
    pub static CLREXPHIST: InstructionDef = InstructionDef::new(
        "CLREXPHIST",
        "CLREXPHIST",
        0x21,
        &[],
        &[],
        0x00ffffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/CLREXPHIST.md",
    );

    /// `MVMUL_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/MVMUL.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::mvmul_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static MVMUL: InstructionDef = InstructionDef::new(
        "MVMUL_BH",
        "MVMUL",
        0x26,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("BroadcastSrcBRow", 19, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x00363c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/MVMUL.md",
    );

    /// `DOTPV_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/DOTPV.md`. Measured the same on Blackhole by `crates/tt-tests/tests/matmul/step9_matmul.rs::matrix_unit_addr_mod_sits_one_bit_lower_on_blackhole`.
    pub static DOTPV: InstructionDef = InstructionDef::new(
        "DOTPV_BH",
        "DOTPV",
        0x29,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("AddrMod", 14, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[],
        0x003e3c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/DOTPV.md",
    );

    /// `GAPOOL_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/GAPOOL.md`. Measured the same on Blackhole by `crates/tt-tests/tests/tensor_ops/step75_fpu_pooling.rs::matrix_pooling_uses_explicit_weights_and_releases_banks`.
    pub static GAPOOL: InstructionDef = InstructionDef::new(
        "GAPOOL_BH",
        "GAPOOL",
        0x34,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("AddrMod", 15, 3, false, None),
            Field::new("DstRow", 0, 10, false, None),
        ],
        &[(Field::new("", 19, 1, false, None), 1)],
        0x00347c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/GAPOOL.md",
    );

    /// `CLEARDVALID`. `TensixTile/TensixCoprocessor/CLEARDVALID.md`, documented for Wormhole and Blackhole alike.
    pub static CLEARDVALID: InstructionDef = InstructionDef::new(
        "CLEARDVALID",
        "CLEARDVALID",
        0x36,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("KeepReadingSameSrc", 1, 1, false, None),
            Field::new("Reset", 0, 1, false, None),
        ],
        &[],
        0x003ffffc,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/CLEARDVALID.md",
    );

    /// `SETRWC`. `TensixTile/TensixCoprocessor/SETRWC.md`, documented for Wormhole and Blackhole alike.
    pub static SETRWC: InstructionDef = InstructionDef::new(
        "SETRWC",
        "SETRWC",
        0x37,
        &[
            Field::new("FlipSrcB", 23, 1, false, None),
            Field::new("FlipSrcA", 22, 1, false, None),
            Field::new("DstCtoCr", 21, 1, false, None),
            Field::new("DstCr", 20, 1, false, None),
            Field::new("SrcBCr", 19, 1, false, None),
            Field::new("SrcACr", 18, 1, false, None),
            Field::new("DstVal", 14, 4, false, None),
            Field::new("SrcBVal", 10, 4, false, None),
            Field::new("SrcAVal", 6, 4, false, None),
            Field::new("Fidelity", 3, 1, false, None),
            Field::new("Dst", 2, 1, false, None),
            Field::new("SrcB", 1, 1, false, None),
            Field::new("SrcA", 0, 1, false, None),
        ],
        &[],
        0x00000030,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SETRWC.md",
    );

    /// `INCRWC`. `TensixTile/TensixCoprocessor/INCRWC.md`, documented for Wormhole and Blackhole alike.
    pub static INCRWC: InstructionDef = InstructionDef::new(
        "INCRWC",
        "INCRWC",
        0x38,
        &[
            Field::new("DstCr", 20, 1, false, None),
            Field::new("SrcBCr", 19, 1, false, None),
            Field::new("SrcACr", 18, 1, false, None),
            Field::new("DstInc", 14, 4, false, None),
            Field::new("SrcBInc", 10, 4, false, None),
            Field::new("SrcAInc", 6, 4, false, None),
        ],
        &[],
        0x00e0003f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/INCRWC.md",
    );

    /// `LOADIND`. `TensixTile/TensixCoprocessor/LOADIND.md`, documented for Wormhole and Blackhole alike.
    pub static LOADIND: InstructionDef = InstructionDef::new(
        "LOADIND",
        "LOADIND",
        0x49,
        &[
            Field::new("Size", 22, 2, false, None),
            Field::new("OffsetHalfReg", 14, 7, false, None),
            Field::new("OffsetIncrement", 12, 2, false, None),
            Field::new("ResultReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[],
        0x00200000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/LOADIND.md",
    );

    /// `STOREIND_L1`. `TensixTile/TensixCoprocessor/STOREIND.md`, documented for Wormhole and Blackhole alike.
    pub static STOREIND_L1: InstructionDef = InstructionDef::new(
        "STOREIND_L1",
        "STOREIND",
        0x66,
        &[
            Field::new("Size", 21, 2, false, None),
            Field::new("OffsetHalfReg", 14, 7, false, None),
            Field::new("OffsetIncrement", 12, 2, false, None),
            Field::new("DataReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/STOREIND.md",
    );

    /// `STOREIND_MMIO`. `TensixTile/TensixCoprocessor/STOREIND.md`, documented for Wormhole and Blackhole alike.
    pub static STOREIND_MMIO: InstructionDef = InstructionDef::new(
        "STOREIND_MMIO",
        "STOREIND",
        0x66,
        &[
            Field::new("OffsetHalfReg", 14, 7, false, None),
            Field::new("OffsetIncrement", 12, 2, false, None),
            Field::new("DataReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[
            (Field::new("", 22, 1, false, None), 1),
            (Field::new("", 23, 1, false, None), 0),
        ],
        0x00200000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/STOREIND.md",
    );

    /// `STOREIND_Src`. `TensixTile/TensixCoprocessor/STOREIND.md`, documented for Wormhole and Blackhole alike.
    pub static STOREIND_Src: InstructionDef = InstructionDef::new(
        "STOREIND_Src",
        "STOREIND",
        0x66,
        &[
            Field::new("StoreToSrcB", 21, 1, false, None),
            Field::new("OffsetHalfReg", 14, 7, false, None),
            Field::new("OffsetIncrement", 12, 2, false, None),
            Field::new("DataReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[
            (Field::new("", 22, 1, false, None), 0),
            (Field::new("", 23, 1, false, None), 0),
        ],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/STOREIND.md",
    );

    /// `LOADREG`. `TensixTile/TensixCoprocessor/LOADREG.md`, documented for Wormhole and Blackhole alike.
    pub static LOADREG: InstructionDef = InstructionDef::new(
        "LOADREG",
        "LOADREG",
        0x68,
        &[
            Field::new("ResultReg", 18, 6, false, None),
            Field::new("AddrLo", 0, 18, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/LOADREG.md",
    );

    /// `STOREREG`. `TensixTile/TensixCoprocessor/STOREREG.md`, documented for Wormhole and Blackhole alike.
    pub static STOREREG: InstructionDef = InstructionDef::new(
        "STOREREG",
        "STOREREG",
        0x67,
        &[
            Field::new("DataReg", 18, 6, false, None),
            Field::new("AddrLo", 0, 18, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/STOREREG.md",
    );

    /// `FLUSHDMA`. `TensixTile/TensixCoprocessor/FLUSHDMA.md`, documented for Wormhole and Blackhole alike.
    pub static FLUSHDMA: InstructionDef = InstructionDef::new(
        "FLUSHDMA",
        "FLUSHDMA",
        0x46,
        &[Field::new("ConditionMask", 0, 4, false, None)],
        &[],
        0x00fffff0,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/FLUSHDMA.md",
    );

    /// `DMANOP`. `TensixTile/TensixCoprocessor/DMANOP.md`, documented for Wormhole and Blackhole alike.
    pub static DMANOP: InstructionDef = InstructionDef::new(
        "DMANOP",
        "DMANOP",
        0x60,
        &[],
        &[],
        0x00ffffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/DMANOP.md",
    );

    /// `ADDDMAREG`. `TensixTile/TensixCoprocessor/ADDDMAREG.md`, documented for Wormhole and Blackhole alike. Measured the same on Blackhole by `crates/tt-tests/tests/isa/step38_gpr_add.rs::adddmareg_adds_two_registers`.
    pub static ADDDMAREG: InstructionDef = InstructionDef::new(
        "ADDDMAREG",
        "ADDDMAREG",
        0x58,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ADDDMAREG.md",
    );

    /// `ADDDMAREGi`. `TensixTile/TensixCoprocessor/ADDDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static ADDDMAREGi: InstructionDef = InstructionDef::new(
        "ADDDMAREGi",
        "ADDDMAREG",
        0x58,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm6", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ADDDMAREG.md",
    );

    /// `SUBDMAREG`. `TensixTile/TensixCoprocessor/SUBDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SUBDMAREG: InstructionDef = InstructionDef::new(
        "SUBDMAREG",
        "SUBDMAREG",
        0x59,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SUBDMAREG.md",
    );

    /// `SUBDMAREGi`. `TensixTile/TensixCoprocessor/SUBDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SUBDMAREGi: InstructionDef = InstructionDef::new(
        "SUBDMAREGi",
        "SUBDMAREG",
        0x59,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm6", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SUBDMAREG.md",
    );

    /// `MULDMAREG`. `TensixTile/TensixCoprocessor/MULDMAREG.md`, documented for Wormhole and Blackhole alike. Measured the same on Blackhole by `crates/tt-tests/tests/isa/step100_scalar_config.rs::scalar_register_and_immediate_semantics`.
    pub static MULDMAREG: InstructionDef = InstructionDef::new(
        "MULDMAREG",
        "MULDMAREG",
        0x5a,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/MULDMAREG.md",
    );

    /// `MULDMAREGi`. `TensixTile/TensixCoprocessor/MULDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static MULDMAREGi: InstructionDef = InstructionDef::new(
        "MULDMAREGi",
        "MULDMAREG",
        0x5a,
        &[
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm6", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x007c0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/MULDMAREG.md",
    );

    /// `BITWOPDMAREG`. `TensixTile/TensixCoprocessor/BITWOPDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static BITWOPDMAREG: InstructionDef = InstructionDef::new(
        "BITWOPDMAREG",
        "BITWOPDMAREG",
        0x5b,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x00600000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/BITWOPDMAREG.md",
    );

    /// `BITWOPDMAREGi`. `TensixTile/TensixCoprocessor/BITWOPDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static BITWOPDMAREGi: InstructionDef = InstructionDef::new(
        "BITWOPDMAREGi",
        "BITWOPDMAREG",
        0x5b,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm6", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x00600000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/BITWOPDMAREG.md",
    );

    /// `SHIFTDMAREG`. `TensixTile/TensixCoprocessor/SHIFTDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SHIFTDMAREG: InstructionDef = InstructionDef::new(
        "SHIFTDMAREG",
        "SHIFTDMAREG",
        0x5c,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x00600000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SHIFTDMAREG.md",
    );

    /// `SHIFTDMAREGi`. `TensixTile/TensixCoprocessor/SHIFTDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static SHIFTDMAREGi: InstructionDef = InstructionDef::new(
        "SHIFTDMAREGi",
        "SHIFTDMAREG",
        0x5c,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm5", 6, 5, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x00600800,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SHIFTDMAREG.md",
    );

    /// `CMPDMAREG`. `TensixTile/TensixCoprocessor/CMPDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static CMPDMAREG: InstructionDef = InstructionDef::new(
        "CMPDMAREG",
        "CMPDMAREG",
        0x5d,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightReg", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 0)],
        0x00600000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/CMPDMAREG.md",
    );

    /// `CMPDMAREGi`. `TensixTile/TensixCoprocessor/CMPDMAREG.md`, documented for Wormhole and Blackhole alike.
    pub static CMPDMAREGi: InstructionDef = InstructionDef::new(
        "CMPDMAREGi",
        "CMPDMAREG",
        0x5d,
        &[
            Field::new("Mode", 18, 3, false, None),
            Field::new("ResultReg", 12, 6, false, None),
            Field::new("RightImm6", 6, 6, false, None),
            Field::new("LeftReg", 0, 6, false, None),
        ],
        &[(Field::new("", 23, 1, false, None), 1)],
        0x00600000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/CMPDMAREG.md",
    );

    /// `ATGETM`. `TensixTile/TensixCoprocessor/ATGETM.md`, documented for Wormhole and Blackhole alike.
    pub static ATGETM: InstructionDef = InstructionDef::new(
        "ATGETM",
        "ATGETM",
        0xa0,
        &[Field::new("Index", 0, 16, false, None)],
        &[],
        0x00ff0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATGETM.md",
    );

    /// `ATRELM`. `TensixTile/TensixCoprocessor/ATRELM.md`, documented for Wormhole and Blackhole alike.
    pub static ATRELM: InstructionDef = InstructionDef::new(
        "ATRELM",
        "ATRELM",
        0xa1,
        &[Field::new("Index", 0, 16, false, None)],
        &[],
        0x00ff0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATRELM.md",
    );

    /// `ATINCGET`. `TensixTile/TensixCoprocessor/ATINCGET.md`, documented for Wormhole and Blackhole alike.
    pub static ATINCGET: InstructionDef = InstructionDef::new(
        "ATINCGET",
        "ATINCGET",
        0x61,
        &[
            Field::new("IntWidth", 14, 5, false, None),
            Field::new("Ofs", 12, 2, false, None),
            Field::new("InOutReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[],
        0x00f80000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATINCGET.md",
    );

    /// `ATINCGETPTR`. `TensixTile/TensixCoprocessor/ATINCGETPTR.md`, documented for Wormhole and Blackhole alike.
    pub static ATINCGETPTR: InstructionDef = InstructionDef::new(
        "ATINCGETPTR",
        "ATINCGETPTR",
        0x62,
        &[
            Field::new("NoIncr", 22, 1, false, None),
            Field::new("IncrLog2", 18, 4, false, None),
            Field::new("IntWidth", 14, 4, false, None),
            Field::new("Ofs", 12, 2, false, None),
            Field::new("ResultReg", 6, 6, false, None),
            Field::new("AddrReg", 0, 6, false, None),
        ],
        &[],
        0x00800000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/ATINCGETPTR.md",
    );

    /// `SFPLOAD_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPLOAD.md`.
    pub static SFPLOAD: InstructionDef = InstructionDef::new(
        "SFPLOAD_BH",
        "SFPLOAD",
        0x70,
        &[
            Field::new("VD", 20, 4, false, None),
            Field::new("Mod0", 16, 4, false, None),
            Field::new("AddrMod", 13, 3, false, None),
            Field::new("Imm10", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPLOAD.md",
    );

    /// `SFPLOADMACRO_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPLOADMACRO.md`.
    pub static SFPLOADMACRO: InstructionDef = InstructionDef::new(
        "SFPLOADMACRO_BH",
        "SFPLOADMACRO",
        0x93,
        &[
            Field::new("MacroIndex", 22, 2, false, None),
            Field::new("VDLo", 20, 2, false, None),
            Field::new("Mod0", 16, 4, false, None),
            Field::new("AddrMod", 13, 3, false, None),
            Field::new("Imm9", 1, 9, false, None),
            Field::new("VDHi", 0, 1, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPLOADMACRO.md",
    );

    /// `SFPSTORE_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPSTORE.md`.
    pub static SFPSTORE: InstructionDef = InstructionDef::new(
        "SFPSTORE_BH",
        "SFPSTORE",
        0x72,
        &[
            Field::new("VD", 20, 4, false, None),
            Field::new("Mod0", 16, 4, false, None),
            Field::new("AddrMod", 13, 3, false, None),
            Field::new("Imm10", 0, 10, false, None),
        ],
        &[],
        0x00001c00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPSTORE.md",
    );

    /// `MOP`. `TensixTile/TensixCoprocessor/MOP.md`, documented for Wormhole and Blackhole alike. Measured the same on Blackhole by `crates/tt-tests/tests/isa/step36_mop.rs::a_mop_expands_as_the_page_models_it`.
    pub static MOP: InstructionDef = InstructionDef::new(
        "MOP",
        "MOP",
        0x01,
        &[
            Field::new("Template", 23, 1, false, None),
            Field::new("Count1", 16, 7, false, None),
            Field::new("MaskLo", 0, 16, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/MOP.md",
    );

    /// `MOP_CFG`. `TensixTile/TensixCoprocessor/MOP_CFG.md`, documented for Wormhole and Blackhole alike. Measured the same on Blackhole by `crates/tt-tests/tests/isa/step36_mop.rs::a_mop_expands_as_the_page_models_it`.
    pub static MOP_CFG: InstructionDef = InstructionDef::new(
        "MOP_CFG",
        "MOP_CFG",
        0x03,
        &[Field::new("MaskHi", 0, 16, false, None)],
        &[],
        0x00ff0000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/MOP_CFG.md",
    );

    /// `SFPLOADI`. `TensixTile/TensixCoprocessor/SFPLOADI.md`, documented for Wormhole and Blackhole alike.
    pub static SFPLOADI: InstructionDef = InstructionDef::new(
        "SFPLOADI",
        "SFPLOADI",
        0x71,
        &[
            Field::new("VD", 20, 4, false, None),
            Field::new("Mod0", 16, 4, false, None),
            Field::new("Imm16", 0, 16, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPLOADI.md",
    );

    /// `SFPIADD`. `TensixTile/TensixCoprocessor/SFPIADD.md`, documented for Wormhole and Blackhole alike.
    pub static SFPIADD: InstructionDef = InstructionDef::new(
        "SFPIADD",
        "SFPIADD",
        0x79,
        &[
            Field::new("Imm12", 12, 12, true, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPIADD.md",
    );

    /// `SFPSWAP`. `TensixTile/TensixCoprocessor/SFPSWAP.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSWAP: InstructionDef = InstructionDef::new(
        "SFPSWAP",
        "SFPSWAP",
        0x92,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSWAP.md",
    );

    /// `SFPCONFIG`. `TensixTile/TensixCoprocessor/SFPCONFIG.md`, documented for Wormhole and Blackhole alike.
    pub static SFPCONFIG: InstructionDef = InstructionDef::new(
        "SFPCONFIG",
        "SFPCONFIG",
        0x91,
        &[
            Field::new("Imm16", 8, 16, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPCONFIG.md",
    );

    /// `SFPMAD`. `TensixTile/TensixCoprocessor/SFPMAD.md`, documented for Wormhole and Blackhole alike.
    pub static SFPMAD: InstructionDef = InstructionDef::new(
        "SFPMAD",
        "SFPMAD",
        0x84,
        &[
            Field::new("VA", 16, 4, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPMAD.md",
    );

    /// `SFPADD`. `TensixTile/TensixCoprocessor/SFPADD.md`, documented for Wormhole and Blackhole alike.
    pub static SFPADD: InstructionDef = InstructionDef::new(
        "SFPADD",
        "SFPADD",
        0x85,
        &[
            Field::new("VA", 16, 4, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPADD.md",
    );

    /// `SFPMUL`. `TensixTile/TensixCoprocessor/SFPMUL.md`, documented for Wormhole and Blackhole alike.
    pub static SFPMUL: InstructionDef = InstructionDef::new(
        "SFPMUL",
        "SFPMUL",
        0x86,
        &[
            Field::new("VA", 16, 4, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPMUL.md",
    );

    /// `SFPLUT`. `TensixTile/TensixCoprocessor/SFPLUT.md`, documented for Wormhole and Blackhole alike.
    pub static SFPLUT: InstructionDef = InstructionDef::new(
        "SFPLUT",
        "SFPLUT",
        0x73,
        &[
            Field::new("VD", 20, 4, false, None),
            Field::new("Mod0", 16, 4, false, None),
        ],
        &[],
        0x0000ffff,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPLUT.md",
    );

    /// `SFPMULI`. `TensixTile/TensixCoprocessor/SFPMULI.md`, documented for Wormhole and Blackhole alike.
    pub static SFPMULI: InstructionDef = InstructionDef::new(
        "SFPMULI",
        "SFPMULI",
        0x74,
        &[
            Field::new("Imm16", 8, 16, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPMULI.md",
    );

    /// `SFPADDI`. `TensixTile/TensixCoprocessor/SFPADDI.md`, documented for Wormhole and Blackhole alike.
    pub static SFPADDI: InstructionDef = InstructionDef::new(
        "SFPADDI",
        "SFPADDI",
        0x75,
        &[
            Field::new("Imm16", 8, 16, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPADDI.md",
    );

    /// `SFPDIVP2`. `TensixTile/TensixCoprocessor/SFPDIVP2.md`, documented for Wormhole and Blackhole alike.
    pub static SFPDIVP2: InstructionDef = InstructionDef::new(
        "SFPDIVP2",
        "SFPDIVP2",
        0x76,
        &[
            Field::new("Imm8", 12, 8, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPDIVP2.md",
    );

    /// `SFPEXEXP`. `TensixTile/TensixCoprocessor/SFPEXEXP.md`, documented for Wormhole and Blackhole alike.
    pub static SFPEXEXP: InstructionDef = InstructionDef::new(
        "SFPEXEXP",
        "SFPEXEXP",
        0x77,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPEXEXP.md",
    );

    /// `SFPEXMAN`. `TensixTile/TensixCoprocessor/SFPEXMAN.md`, documented for Wormhole and Blackhole alike.
    pub static SFPEXMAN: InstructionDef = InstructionDef::new(
        "SFPEXMAN",
        "SFPEXMAN",
        0x78,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPEXMAN.md",
    );

    /// `SFPSHFT`. `TensixTile/TensixCoprocessor/SFPSHFT.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSHFT: InstructionDef = InstructionDef::new(
        "SFPSHFT",
        "SFPSHFT",
        0x7a,
        &[
            Field::new("Imm12", 12, 12, true, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSHFT.md",
    );

    /// `SFPSETCC`. `TensixTile/TensixCoprocessor/SFPSETCC.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSETCC: InstructionDef = InstructionDef::new(
        "SFPSETCC",
        "SFPSETCC",
        0x7b,
        &[
            Field::new("Imm1", 12, 1, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ffe000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSETCC.md",
    );

    /// `SFPMOV`. `TensixTile/TensixCoprocessor/SFPMOV.md`, documented for Wormhole and Blackhole alike.
    pub static SFPMOV: InstructionDef = InstructionDef::new(
        "SFPMOV",
        "SFPMOV",
        0x7c,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPMOV.md",
    );

    /// `SFPABS`. `TensixTile/TensixCoprocessor/SFPABS.md`, documented for Wormhole and Blackhole alike.
    pub static SFPABS: InstructionDef = InstructionDef::new(
        "SFPABS",
        "SFPABS",
        0x7d,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPABS.md",
    );

    /// `SFPAND_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPAND.md`.
    pub static SFPAND: InstructionDef = InstructionDef::new(
        "SFPAND_BH",
        "SFPAND",
        0x7e,
        &[
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ff0000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPAND.md",
    );

    /// `SFPOR_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPOR.md`.
    pub static SFPOR: InstructionDef = InstructionDef::new(
        "SFPOR_BH",
        "SFPOR",
        0x7f,
        &[
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ff0000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPOR.md",
    );

    /// `SFPNOT`. `TensixTile/TensixCoprocessor/SFPNOT.md`, documented for Wormhole and Blackhole alike.
    pub static SFPNOT: InstructionDef = InstructionDef::new(
        "SFPNOT",
        "SFPNOT",
        0x80,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
        ],
        &[],
        0x00fff00f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPNOT.md",
    );

    /// `SFPLZ`. `TensixTile/TensixCoprocessor/SFPLZ.md`, documented for Wormhole and Blackhole alike.
    pub static SFPLZ: InstructionDef = InstructionDef::new(
        "SFPLZ",
        "SFPLZ",
        0x81,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPLZ.md",
    );

    /// `SFPSETEXP`. `TensixTile/TensixCoprocessor/SFPSETEXP.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSETEXP: InstructionDef = InstructionDef::new(
        "SFPSETEXP",
        "SFPSETEXP",
        0x82,
        &[
            Field::new("Imm8", 12, 8, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSETEXP.md",
    );

    /// `SFPSETMAN`. `TensixTile/TensixCoprocessor/SFPSETMAN.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSETMAN: InstructionDef = InstructionDef::new(
        "SFPSETMAN",
        "SFPSETMAN",
        0x83,
        &[
            Field::new("Imm12", 12, 12, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00000000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSETMAN.md",
    );

    /// `SFPPUSHC_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPPUSHC.md`.
    pub static SFPPUSHC: InstructionDef = InstructionDef::new(
        "SFPPUSHC_BH",
        "SFPPUSHC",
        0x87,
        &[
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ffff00,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPPUSHC.md",
    );

    /// `SFPPOPC`. `TensixTile/TensixCoprocessor/SFPPOPC.md`, documented for Wormhole and Blackhole alike.
    pub static SFPPOPC: InstructionDef = InstructionDef::new(
        "SFPPOPC",
        "SFPPOPC",
        0x88,
        &[
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ffff00,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPPOPC.md",
    );

    /// `SFPSETSGN`. `TensixTile/TensixCoprocessor/SFPSETSGN.md`, documented for Wormhole and Blackhole alike.
    pub static SFPSETSGN: InstructionDef = InstructionDef::new(
        "SFPSETSGN",
        "SFPSETSGN",
        0x89,
        &[
            Field::new("Imm1", 12, 1, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ffe000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPSETSGN.md",
    );

    /// `SFPENCC`. `TensixTile/TensixCoprocessor/SFPENCC.md`, documented for Wormhole and Blackhole alike.
    pub static SFPENCC: InstructionDef = InstructionDef::new(
        "SFPENCC",
        "SFPENCC",
        0x8a,
        &[
            Field::new("Imm2", 12, 2, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ffcf00,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPENCC.md",
    );

    /// `SFPCOMPC`. `TensixTile/TensixCoprocessor/SFPCOMPC.md`, documented for Wormhole and Blackhole alike.
    pub static SFPCOMPC: InstructionDef = InstructionDef::new(
        "SFPCOMPC",
        "SFPCOMPC",
        0x8b,
        &[Field::new("VD", 4, 4, false, None)],
        &[],
        0x00ffff0f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPCOMPC.md",
    );

    /// `SFPTRANSP`. `TensixTile/TensixCoprocessor/SFPTRANSP.md`, documented for Wormhole and Blackhole alike.
    pub static SFPTRANSP: InstructionDef = InstructionDef::new(
        "SFPTRANSP",
        "SFPTRANSP",
        0x8c,
        &[Field::new("VD", 4, 4, false, None)],
        &[],
        0x00ffff0f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPTRANSP.md",
    );

    /// `SFPXOR`. `TensixTile/TensixCoprocessor/SFPXOR.md`, documented for Wormhole and Blackhole alike.
    pub static SFPXOR: InstructionDef = InstructionDef::new(
        "SFPXOR",
        "SFPXOR",
        0x8d,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
        ],
        &[],
        0x00fff00f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPXOR.md",
    );

    /// `SFPSTOCHRND_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPSTOCHRND.md`.
    pub static SFPSTOCHRND: InstructionDef = InstructionDef::new(
        "SFPSTOCHRND_BH",
        "SFP_STOCH_RND",
        0x8e,
        &[
            Field::new("RoundingMode", 21, 2, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 3, false, None),
        ],
        &[],
        0x009f0008,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPSTOCHRND.md",
    );

    /// `SFPSTOCHRNDi_BH`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPSTOCHRND.md`.
    pub static SFPSTOCHRNDi: InstructionDef = InstructionDef::new(
        "SFPSTOCHRNDi_BH",
        "SFP_STOCH_RND",
        0x8e,
        &[
            Field::new("RoundingMode", 21, 2, false, None),
            Field::new("Imm5", 16, 5, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("UseImm5", 3, 1, false, None),
            Field::new("Mod1", 0, 3, false, None),
        ],
        &[],
        0x00800000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPSTOCHRND.md",
    );

    /// `SFPNOP`. `TensixTile/TensixCoprocessor/SFPNOP.md`, documented for Wormhole and Blackhole alike.
    pub static SFPNOP: InstructionDef = InstructionDef::new(
        "SFPNOP",
        "SFPNOP",
        0x8f,
        &[],
        &[(Field::new("", 7, 1, false, None), 0)],
        0x00ffff7f,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPNOP.md",
    );

    /// `SFPCAST`. `TensixTile/TensixCoprocessor/SFPCAST.md`, documented for Wormhole and Blackhole alike.
    pub static SFPCAST: InstructionDef = InstructionDef::new(
        "SFPCAST",
        "SFPCAST",
        0x90,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/SFPCAST.md",
    );

    /// `SFPLE`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPLE.md`.
    pub static SFPLE: InstructionDef = InstructionDef::new(
        "SFPLE",
        "SFPLE",
        0x96,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPLE.md",
    );

    /// `SFPGT`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPGT.md`.
    pub static SFPGT: InstructionDef = InstructionDef::new(
        "SFPGT",
        "SFPGT",
        0x97,
        &[
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00fff000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPGT.md",
    );

    /// `SFPMUL24`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPMUL24.md`.
    pub static SFPMUL24: InstructionDef = InstructionDef::new(
        "SFPMUL24",
        "SFPMUL24",
        0x98,
        &[
            Field::new("VA", 16, 4, false, None),
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00f00000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPMUL24.md",
    );

    /// `SFPARECIP`. Documented for Blackhole in `TensixTile/TensixCoprocessor/SFPARECIP.md`.
    pub static SFPARECIP: InstructionDef = InstructionDef::new(
        "SFPARECIP",
        "SFPARECIP",
        0x99,
        &[
            Field::new("VB", 12, 4, false, None),
            Field::new("VC", 8, 4, false, None),
            Field::new("VD", 4, 4, false, None),
            Field::new("Mod1", 0, 4, false, None),
        ],
        &[],
        0x00ff0000,
        Provenance::Blackhole,
        "TensixTile/TensixCoprocessor/SFPARECIP.md",
    );

    /// `UNPACR_Regular`. `TensixTile/TensixCoprocessor/UNPACR_Regular.md`, documented for Wormhole and Blackhole alike.
    pub static UNPACR_Regular: InstructionDef = InstructionDef::new(
        "UNPACR_Regular",
        "UNPACR",
        0x42,
        &[
            Field::new("WhichUnpacker", 23, 1, false, None),
            Field::new("Ch1YInc", 21, 2, false, None),
            Field::new("Ch1ZInc", 19, 2, false, None),
            Field::new("Ch0YInc", 17, 2, false, None),
            Field::new("Ch0ZInc", 15, 2, false, None),
            Field::new("ContextNumber", 10, 3, false, None),
            Field::new("ContextADC", 8, 2, false, None),
            Field::new("MultiContextMode", 7, 1, false, None),
            Field::new("FlipSrc", 6, 1, false, None),
            Field::new("AllDatumsAreZero", 4, 1, false, None),
            Field::new("UseContextCounter", 3, 1, false, None),
            Field::new("RowSearch", 2, 1, false, None),
        ],
        &[
            (Field::new("", 0, 1, false, None), 1),
            (Field::new("", 1, 1, false, None), 0),
            (Field::new("", 13, 1, false, None), 0),
        ],
        0x00004020,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/UNPACR_Regular.md",
    );

    /// `UNPACR_IncrementContextCounter`. `TensixTile/TensixCoprocessor/UNPACR.md`, documented for Wormhole and Blackhole alike.
    pub static UNPACR_IncrementContextCounter: InstructionDef = InstructionDef::new(
        "UNPACR_IncrementContextCounter",
        "UNPACR",
        0x42,
        &[Field::new("WhichUnpacker", 23, 1, false, None)],
        &[
            (Field::new("", 1, 1, false, None), 0),
            (Field::new("", 13, 1, false, None), 1),
        ],
        0x007fdffd,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/UNPACR.md",
    );

    /// `UNPACR_FlushCache`. `TensixTile/TensixCoprocessor/UNPACR.md`, documented for Wormhole and Blackhole alike.
    pub static UNPACR_FlushCache: InstructionDef = InstructionDef::new(
        "UNPACR_FlushCache",
        "UNPACR",
        0x42,
        &[
            Field::new("WhichUnpacker", 23, 1, false, None),
            Field::new("MultiContextMode", 7, 1, false, None),
        ],
        &[(Field::new("", 1, 1, false, None), 1)],
        0x007fff7d,
        Provenance::SharedWithWormhole,
        "TensixTile/TensixCoprocessor/UNPACR.md",
    );

    /// `UNPACR_NOP_OverlayClear0`. **`UNVERIFIED`.** `TensixTile/TensixCoprocessor/UNPACR_NOP.md` gives this layout for Wormhole alone, so on Blackhole it is a hypothesis at best until silicon or the simulator confirms it.
    pub static UNPACR_NOP_OverlayClear0: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_OverlayClear0",
        "UNPACR_NOP",
        0x43,
        &[Field::new("WhichUnpacker", 23, 1, false, None)],
        &[(Field::new("", 0, 3, false, None), 0)],
        0x007ffff8,
        Provenance::WormholeOnly,
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// `UNPACR_NOP_OverlayClear3`. **`UNVERIFIED`.** `TensixTile/TensixCoprocessor/UNPACR_NOP.md` gives this layout for Wormhole alone, so on Blackhole it is a hypothesis at best until silicon or the simulator confirms it.
    pub static UNPACR_NOP_OverlayClear3: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_OverlayClear3",
        "UNPACR_NOP",
        0x43,
        &[
            Field::new("WhichUnpacker", 23, 1, false, None),
            Field::new("WhichStream", 16, 6, false, None),
            Field::new("ClearCount", 4, 11, false, None),
        ],
        &[(Field::new("", 0, 3, false, None), 3)],
        0x00408008,
        Provenance::WormholeOnly,
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// `UNPACR_NOP_Nop`. **`UNVERIFIED`.** `TensixTile/TensixCoprocessor/UNPACR_NOP.md` gives this layout for Wormhole alone, so on Blackhole it is a hypothesis at best until silicon or the simulator confirms it.
    pub static UNPACR_NOP_Nop: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_Nop",
        "UNPACR_NOP",
        0x43,
        &[Field::new("WhichUnpacker", 23, 1, false, None)],
        &[(Field::new("", 0, 3, false, None), 2)],
        0x007ffff8,
        Provenance::WormholeOnly,
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// `UNPACR_NOP_SETREG`. **`UNVERIFIED`.** `TensixTile/TensixCoprocessor/UNPACR_NOP.md` gives this layout for Wormhole alone, so on Blackhole it is a hypothesis at best until silicon or the simulator confirms it.
    pub static UNPACR_NOP_SETREG: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_SETREG",
        "UNPACR_NOP",
        0x43,
        &[
            Field::new("WhichUnpacker", 23, 1, false, None),
            Field::new("AddrSel", 22, 1, false, None),
            Field::new("AddrMid", 16, 6, false, None),
            Field::new("Value11", 4, 11, false, None),
            Field::new("Accumulate", 3, 1, false, None),
        ],
        &[(Field::new("", 0, 3, false, None), 4)],
        0x00008000,
        Provenance::WormholeOnly,
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// `UNPACR_NOP_SETDVALID_BH`. **`MEASURED`** on Blackhole silicon by `crates/tt-tests/tests/isa/step104_unpacker_handover.rs::llk_nonclearing_dvalid_a, crates/tt-tests/tests/isa/step104_unpacker_handover.rs::llk_nonclearing_dvalid_b`. Replaces Wormhole fixed mode 7 with the bounded non-clearing publication profile 0x1e9; only WhichUnpacker varies. C1/C2 retirement and C5/C6 ownership waits remain required. ttsim refuses this format-selector flavor. `TensixTile/TensixCoprocessor/UNPACR_NOP.md` describes it as measured (no datum written, the bank given to the Matrix Unit) and calls it `UnsupportedFunctionality`.
    pub static UNPACR_NOP_SETDVALID: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_SETDVALID_BH",
        "UNPACR_NOP",
        0x43,
        &[Field::new("WhichUnpacker", 23, 1, false, None)],
        &[(Field::new("", 0, 9, false, None), 489)],
        0x007ffe00,
        Provenance::Measured { evidence: "crates/tt-tests/tests/isa/step104_unpacker_handover.rs::llk_nonclearing_dvalid_a, crates/tt-tests/tests/isa/step104_unpacker_handover.rs::llk_nonclearing_dvalid_b", moved: &[], dropped: &[], widened: &[] },
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// `UNPACR_NOP_ZEROSRC_BH`. **`MEASURED`** on ttsim or silicon by `crates/tt-tests/tests/isa/step103_source_banks.rs::unpacr_zero_blackhole_bank_and_clear_value_fields, crates/tt-tests/tests/isa/step103_source_banks.rs::unpacr_zero_waits_on_current_unpacker_bank_with_matrix_bank_held`: the only diagram is Wormhole's (`TensixTile/TensixCoprocessor/UNPACR_NOP.md`), and on Blackhole `BothBanks`, `WaitLikeUnpacr` sit elsewhere. `NegativeInfSrcA` has a different width on Blackhole. The page gives Blackhole's layout in words, and they agree.
    pub static UNPACR_NOP_ZEROSRC: InstructionDef = InstructionDef::new(
        "UNPACR_NOP_ZEROSRC_BH",
        "UNPACR_NOP",
        0x43,
        &[Field::new("WhichUnpacker", 23, 1, false, None), Field::new("WaitLikeUnpacr", 5, 1, false, None), Field::new("BothBanks", 4, 1, false, None), Field::new("NegativeInfSrcA", 2, 2, false, None)],
        &[(Field::new("", 0, 2, false, None), 1), (Field::new("", 6, 1, false, None), 0)],
        0x007fff80,
        Provenance::Measured { evidence: "crates/tt-tests/tests/isa/step103_source_banks.rs::unpacr_zero_blackhole_bank_and_clear_value_fields, crates/tt-tests/tests/isa/step103_source_banks.rs::unpacr_zero_waits_on_current_unpacker_bank_with_matrix_bank_held", moved: &["BothBanks", "WaitLikeUnpacr"], dropped: &[], widened: &["NegativeInfSrcA"] },
        "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
    );

    /// Encodings Blackhole replaces. Present so that the difference is
    /// visible and testable, not so that they can be used here.
    pub mod wormhole {
        use super::super::*;

        /// `STALLWAIT`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/STALLWAIT.md`. Blackhole replaces it with `STALLWAIT_BH`; use that instead.
        pub static STALLWAIT: InstructionDef = InstructionDef::new(
            "STALLWAIT",
            "STALLWAIT",
            0xa2,
            &[
                Field::new("BlockMask", 15, 9, false, None),
                Field::new("ConditionMask", 0, 15, false, None),
            ],
            &[],
            0x00000000,
            Provenance::SupersededOnBlackhole { by: "STALLWAIT_BH" },
            "TensixTile/TensixCoprocessor/STALLWAIT.md",
        );

        /// `PACR`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/PACR.md`. Blackhole replaces it with `PACR_BH`; use that instead.
        pub static PACR: InstructionDef = InstructionDef::new(
            "PACR",
            "PACR",
            0x41,
            &[
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("ZeroWrite", 12, 1, false, None),
                Field::new("PackerMask", 8, 4, false, None),
                Field::new("OvrdThreadId", 7, 1, false, None),
                Field::new("Concat", 4, 1, false, None),
                Field::new("Flush", 1, 1, false, None),
                Field::new("Last", 0, 1, false, None),
            ],
            &[(Field::new("", 23, 1, false, None), 0)],
            0x007e606c,
            Provenance::SupersededOnBlackhole { by: "PACR_BH" },
            "TensixTile/TensixCoprocessor/PACR.md",
        );

        /// `SFPLUTFP32`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPLUTFP32.md`. Blackhole replaces it with `SFPLUTFP32_BH`; use that instead.
        pub static SFPLUTFP32: InstructionDef = InstructionDef::new(
            "SFPLUTFP32",
            "SFPLUTFP32",
            0x95,
            &[
                Field::new("VD", 4, 4, false, None),
                Field::new("Mod1", 0, 4, false, None),
            ],
            &[],
            0x00ffff00,
            Provenance::SupersededOnBlackhole {
                by: "SFPLUTFP32_BH",
            },
            "TensixTile/TensixCoprocessor/SFPLUTFP32.md",
        );

        /// `MOVD2A`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVD2A.md`. Blackhole replaces it with `MOVD2A_BH`; use that instead.
        pub static MOVD2A: InstructionDef = InstructionDef::new(
            "MOVD2A",
            "MOVD2A",
            0x08,
            &[
                Field::new("UseDst32bLo", 23, 1, false, None),
                Field::new("SrcRow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move4Rows", 13, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00005c00,
            Provenance::SupersededOnBlackhole { by: "MOVD2A_BH" },
            "TensixTile/TensixCoprocessor/MOVD2A.md",
        );

        /// `MOVD2B`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVD2B.md`. Blackhole replaces it with `MOVD2B_BH`; use that instead.
        pub static MOVD2B: InstructionDef = InstructionDef::new(
            "MOVD2B",
            "MOVD2B",
            0x0a,
            &[
                Field::new("UseDst32bLo", 23, 1, false, None),
                Field::new("SrcRow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move4Rows", 13, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00005c00,
            Provenance::SupersededOnBlackhole { by: "MOVD2B_BH" },
            "TensixTile/TensixCoprocessor/MOVD2B.md",
        );

        /// `MOVB2A`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVB2A.md`. Blackhole replaces it with `MOVB2A_BH`; use that instead.
        pub static MOVB2A: InstructionDef = InstructionDef::new(
            "MOVB2A",
            "MOVB2A",
            0x0b,
            &[
                Field::new("SrcARow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move4Rows", 13, 1, false, None),
                Field::new("SrcBRow", 0, 6, false, None),
            ],
            &[],
            0x00805fc0,
            Provenance::SupersededOnBlackhole { by: "MOVB2A_BH" },
            "TensixTile/TensixCoprocessor/MOVB2A.md",
        );

        /// `MOVDBGA2D`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVDBGA2D.md`. Blackhole replaces it with `MOVDBGA2D_BH`; use that instead.
        pub static MOVDBGA2D: InstructionDef = InstructionDef::new(
            "MOVDBGA2D",
            "MOVDBGA2D",
            0x09,
            &[
                Field::new("UseDst32bLo", 23, 1, false, None),
                Field::new("SrcRow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move8Rows", 13, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00005c00,
            Provenance::SupersededOnBlackhole { by: "MOVDBGA2D_BH" },
            "TensixTile/TensixCoprocessor/MOVDBGA2D.md",
        );

        /// `MOVA2D`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVA2D.md`. Blackhole replaces it with `MOVA2D_BH`; use that instead.
        pub static MOVA2D: InstructionDef = InstructionDef::new(
            "MOVA2D",
            "MOVA2D",
            0x12,
            &[
                Field::new("UseDst32bLo", 23, 1, false, None),
                Field::new("SrcRow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move8Rows", 13, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00005c00,
            Provenance::SupersededOnBlackhole { by: "MOVA2D_BH" },
            "TensixTile/TensixCoprocessor/MOVA2D.md",
        );

        /// `MOVB2D`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MOVB2D.md`. Blackhole replaces it with `MOVB2D_BH`; use that instead.
        pub static MOVB2D: InstructionDef = InstructionDef::new(
            "MOVB2D",
            "MOVB2D",
            0x13,
            &[
                Field::new("UseDst32bLo", 23, 1, false, None),
                Field::new("SrcRow", 17, 6, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Move4Rows", 14, 1, false, None),
                Field::new("Broadcast1RowTo8", 13, 1, false, None),
                Field::new("BroadcastCol0", 12, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00000c00,
            Provenance::SupersededOnBlackhole { by: "MOVB2D_BH" },
            "TensixTile/TensixCoprocessor/MOVB2D.md",
        );

        /// `ELWMUL`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/ELWMUL.md`. Blackhole replaces it with `ELWMUL_BH`; use that instead.
        pub static ELWMUL: InstructionDef = InstructionDef::new(
            "ELWMUL",
            "ELWMUL",
            0x27,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("BroadcastSrcBRow", 20, 1, false, None),
                Field::new("BroadcastSrcBCol0", 19, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00267c00,
            Provenance::SupersededOnBlackhole { by: "ELWMUL_BH" },
            "TensixTile/TensixCoprocessor/ELWMUL.md",
        );

        /// `ELWADD`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/ELWADD.md`. Blackhole replaces it with `ELWADD_BH`; use that instead.
        pub static ELWADD: InstructionDef = InstructionDef::new(
            "ELWADD",
            "ELWADD",
            0x28,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("AddDst", 21, 1, false, None),
                Field::new("BroadcastSrcBRow", 20, 1, false, None),
                Field::new("BroadcastSrcBCol0", 19, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00067c00,
            Provenance::SupersededOnBlackhole { by: "ELWADD_BH" },
            "TensixTile/TensixCoprocessor/ELWADD.md",
        );

        /// `ELWSUB`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/ELWSUB.md`. Blackhole replaces it with `ELWSUB_BH`; use that instead.
        pub static ELWSUB: InstructionDef = InstructionDef::new(
            "ELWSUB",
            "ELWSUB",
            0x30,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("AddDst", 21, 1, false, None),
                Field::new("BroadcastSrcBRow", 20, 1, false, None),
                Field::new("BroadcastSrcBCol0", 19, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00067c00,
            Provenance::SupersededOnBlackhole { by: "ELWSUB_BH" },
            "TensixTile/TensixCoprocessor/ELWSUB.md",
        );

        /// `GMPOOL`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/GMPOOL.md`. Blackhole replaces it with `GMPOOL_BH`; use that instead.
        pub static GMPOOL: InstructionDef = InstructionDef::new(
            "GMPOOL",
            "GMPOOL",
            0x33,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("ArgMax", 14, 1, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[(Field::new("", 19, 1, false, None), 1)],
            0x00363c00,
            Provenance::SupersededOnBlackhole { by: "GMPOOL_BH" },
            "TensixTile/TensixCoprocessor/GMPOOL.md",
        );

        /// `ZEROACC`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/ZEROACC.md`. Blackhole replaces it with `ZEROACC_BH`; use that instead.
        pub static ZEROACC: InstructionDef = InstructionDef::new(
            "ZEROACC",
            "ZEROACC",
            0x10,
            &[
                Field::new("UseDst32b", 21, 1, false, None),
                Field::new("Mode", 19, 2, false, None),
                Field::new("Revert", 18, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("Imm10", 0, 10, false, None),
            ],
            &[],
            0x00c27c00,
            Provenance::SupersededOnBlackhole { by: "ZEROACC_BH" },
            "TensixTile/TensixCoprocessor/ZEROACC.md",
        );

        /// `SHIFTXB`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SHIFTXB.md`. Blackhole replaces it with `SHIFTXB_BH`; use that instead.
        pub static SHIFTXB: InstructionDef = InstructionDef::new(
            "SHIFTXB",
            "SHIFTXB",
            0x18,
            &[
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("ShiftInZero", 10, 1, false, None),
                Field::new("SrcRow", 0, 6, false, None),
            ],
            &[],
            0x00fe7bc0,
            Provenance::SupersededOnBlackhole { by: "SHIFTXB_BH" },
            "TensixTile/TensixCoprocessor/SHIFTXB.md",
        );

        /// `MVMUL`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/MVMUL.md`. Blackhole replaces it with `MVMUL_BH`; use that instead.
        pub static MVMUL: InstructionDef = InstructionDef::new(
            "MVMUL",
            "MVMUL",
            0x26,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("BroadcastSrcBRow", 19, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x00367c00,
            Provenance::SupersededOnBlackhole { by: "MVMUL_BH" },
            "TensixTile/TensixCoprocessor/MVMUL.md",
        );

        /// `DOTPV`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/DOTPV.md`. Blackhole replaces it with `DOTPV_BH`; use that instead.
        pub static DOTPV: InstructionDef = InstructionDef::new(
            "DOTPV",
            "DOTPV",
            0x29,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[],
            0x003e7c00,
            Provenance::SupersededOnBlackhole { by: "DOTPV_BH" },
            "TensixTile/TensixCoprocessor/DOTPV.md",
        );

        /// `GAPOOL`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/GAPOOL.md`. Blackhole replaces it with `GAPOOL_BH`; use that instead.
        pub static GAPOOL: InstructionDef = InstructionDef::new(
            "GAPOOL",
            "GAPOOL",
            0x34,
            &[
                Field::new("FlipSrcB", 23, 1, false, None),
                Field::new("FlipSrcA", 22, 1, false, None),
                Field::new("AddrMod", 15, 2, false, None),
                Field::new("DstRow", 0, 10, false, None),
            ],
            &[(Field::new("", 19, 1, false, None), 1)],
            0x00367c00,
            Provenance::SupersededOnBlackhole { by: "GAPOOL_BH" },
            "TensixTile/TensixCoprocessor/GAPOOL.md",
        );

        /// `SFPLOAD`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPLOAD.md`. Blackhole replaces it with `SFPLOAD_BH`; use that instead.
        pub static SFPLOAD: InstructionDef = InstructionDef::new(
            "SFPLOAD",
            "SFPLOAD",
            0x70,
            &[
                Field::new("VD", 20, 4, false, None),
                Field::new("Mod0", 16, 4, false, None),
                Field::new("AddrMod", 14, 2, false, None),
                Field::new("Imm10", 0, 10, false, None),
            ],
            &[],
            0x00003c00,
            Provenance::SupersededOnBlackhole { by: "SFPLOAD_BH" },
            "TensixTile/TensixCoprocessor/SFPLOAD.md",
        );

        /// `SFPLOADMACRO`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPLOADMACRO.md`. Blackhole replaces it with `SFPLOADMACRO_BH`; use that instead.
        pub static SFPLOADMACRO: InstructionDef = InstructionDef::new(
            "SFPLOADMACRO",
            "SFPLOADMACRO",
            0x93,
            &[
                Field::new("MacroIndex", 22, 2, false, None),
                Field::new("VDLo", 20, 2, false, None),
                Field::new("Mod0", 16, 4, false, None),
                Field::new("AddrMod", 14, 2, false, None),
                Field::new("Imm9", 1, 9, false, None),
                Field::new("VDHi", 0, 1, false, None),
            ],
            &[],
            0x00003c00,
            Provenance::SupersededOnBlackhole {
                by: "SFPLOADMACRO_BH",
            },
            "TensixTile/TensixCoprocessor/SFPLOADMACRO.md",
        );

        /// `SFPSTORE`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPSTORE.md`. Blackhole replaces it with `SFPSTORE_BH`; use that instead.
        pub static SFPSTORE: InstructionDef = InstructionDef::new(
            "SFPSTORE",
            "SFPSTORE",
            0x72,
            &[
                Field::new("VD", 20, 4, false, None),
                Field::new("Mod0", 16, 4, false, None),
                Field::new("AddrMod", 14, 2, false, None),
                Field::new("Imm10", 0, 10, false, None),
            ],
            &[],
            0x00003c00,
            Provenance::SupersededOnBlackhole { by: "SFPSTORE_BH" },
            "TensixTile/TensixCoprocessor/SFPSTORE.md",
        );

        /// `SFPAND`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPAND.md`. Blackhole replaces it with `SFPAND_BH`; use that instead.
        pub static SFPAND: InstructionDef = InstructionDef::new(
            "SFPAND",
            "SFPAND",
            0x7e,
            &[
                Field::new("VC", 8, 4, false, None),
                Field::new("VD", 4, 4, false, None),
            ],
            &[],
            0x00fff00f,
            Provenance::SupersededOnBlackhole { by: "SFPAND_BH" },
            "TensixTile/TensixCoprocessor/SFPAND.md",
        );

        /// `SFPOR`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPOR.md`. Blackhole replaces it with `SFPOR_BH`; use that instead.
        pub static SFPOR: InstructionDef = InstructionDef::new(
            "SFPOR",
            "SFPOR",
            0x7f,
            &[
                Field::new("VC", 8, 4, false, None),
                Field::new("VD", 4, 4, false, None),
            ],
            &[],
            0x00fff00f,
            Provenance::SupersededOnBlackhole { by: "SFPOR_BH" },
            "TensixTile/TensixCoprocessor/SFPOR.md",
        );

        /// `SFPPUSHC`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPPUSHC.md`. Blackhole replaces it with `SFPPUSHC_BH`; use that instead.
        pub static SFPPUSHC: InstructionDef = InstructionDef::new(
            "SFPPUSHC",
            "SFPPUSHC",
            0x87,
            &[Field::new("VD", 4, 4, false, None)],
            &[(Field::new("", 0, 4, false, None), 0)],
            0x00ffff00,
            Provenance::SupersededOnBlackhole { by: "SFPPUSHC_BH" },
            "TensixTile/TensixCoprocessor/SFPPUSHC.md",
        );

        /// `SFPSTOCHRND`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPSTOCHRND.md`. Blackhole replaces it with `SFPSTOCHRND_BH`; use that instead.
        pub static SFPSTOCHRND: InstructionDef = InstructionDef::new(
            "SFPSTOCHRND",
            "SFP_STOCH_RND",
            0x8e,
            &[
                Field::new("RoundingMode", 21, 1, false, None),
                Field::new("VC", 8, 4, false, None),
                Field::new("VD", 4, 4, false, None),
                Field::new("Mod1", 0, 3, false, None),
            ],
            &[],
            0x00dff008,
            Provenance::SupersededOnBlackhole {
                by: "SFPSTOCHRND_BH",
            },
            "TensixTile/TensixCoprocessor/SFPSTOCHRND.md",
        );

        /// `SFPSTOCHRNDi`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/SFPSTOCHRND.md`. Blackhole replaces it with `SFPSTOCHRNDi_BH`; use that instead.
        pub static SFPSTOCHRNDi: InstructionDef = InstructionDef::new(
            "SFPSTOCHRNDi",
            "SFP_STOCH_RND",
            0x8e,
            &[
                Field::new("RoundingMode", 21, 1, false, None),
                Field::new("Imm5", 16, 5, false, None),
                Field::new("VB", 12, 4, false, None),
                Field::new("VC", 8, 4, false, None),
                Field::new("VD", 4, 4, false, None),
                Field::new("UseImm5", 3, 1, false, None),
                Field::new("Mod1", 0, 3, false, None),
            ],
            &[],
            0x00c00000,
            Provenance::SupersededOnBlackhole {
                by: "SFPSTOCHRNDi_BH",
            },
            "TensixTile/TensixCoprocessor/SFPSTOCHRND.md",
        );

        /// `UNPACR_NOP_ZEROSRC`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/UNPACR_NOP.md`. Blackhole replaces it with `UNPACR_NOP_ZEROSRC_BH`; use that instead.
        pub static UNPACR_NOP_ZEROSRC: InstructionDef = InstructionDef::new(
            "UNPACR_NOP_ZEROSRC",
            "UNPACR_NOP",
            0x43,
            &[
                Field::new("WhichUnpacker", 23, 1, false, None),
                Field::new("WaitLikeUnpacr", 4, 1, false, None),
                Field::new("BothBanks", 3, 1, false, None),
                Field::new("NegativeInfSrcA", 2, 1, false, None),
            ],
            &[
                (Field::new("", 0, 2, false, None), 1),
                (Field::new("", 6, 1, false, None), 0),
            ],
            0x007fffa0,
            Provenance::SupersededOnBlackhole {
                by: "UNPACR_NOP_ZEROSRC_BH",
            },
            "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
        );

        /// `UNPACR_NOP_SETDVALID`. **Wormhole's encoding**, from `TensixTile/TensixCoprocessor/UNPACR_NOP.md`. Blackhole replaces it with `UNPACR_NOP_SETDVALID_BH`; use that instead.
        pub static UNPACR_NOP_SETDVALID: InstructionDef = InstructionDef::new(
            "UNPACR_NOP_SETDVALID",
            "UNPACR_NOP",
            0x43,
            &[Field::new("WhichUnpacker", 23, 1, false, None)],
            &[(Field::new("", 0, 3, false, None), 7)],
            0x007ffff8,
            Provenance::SupersededOnBlackhole {
                by: "UNPACR_NOP_SETDVALID_BH",
            },
            "TensixTile/TensixCoprocessor/UNPACR_NOP.md",
        );
    }
}

/// Every instruction encoding, for table-wide checks.
pub static ALL: &[&InstructionDef] = &[
    &defs::ATCAS,
    &defs::ATSWAP,
    &defs::RMWCIB0,
    &defs::RMWCIB1,
    &defs::RMWCIB2,
    &defs::RMWCIB3,
    &defs::SETDMAREG_Immediate,
    &defs::SETDMAREG_Special,
    &defs::wormhole::STALLWAIT,
    &defs::STALLWAIT,
    &defs::SEMWAIT,
    &defs::STREAMWAIT,
    &defs::REPLAY,
    &defs::wormhole::PACR,
    &defs::PACR,
    &defs::PACR_SETREG,
    &defs::SFPSHFT2,
    &defs::SFPSHFT2b,
    &defs::wormhole::SFPLUTFP32,
    &defs::SFPLUTFP32,
    &defs::REG2FLOP_Configuration,
    &defs::REG2FLOP_ADC,
    &defs::XMOV,
    &defs::WRCFG,
    &defs::RDCFG,
    &defs::SETC16,
    &defs::STREAMWRCFG,
    &defs::CFGSHIFTMASK,
    &defs::SETADC,
    &defs::SETADCXY,
    &defs::INCADCXY,
    &defs::ADDRCRXY,
    &defs::SETADCZW,
    &defs::RESOURCEDECL,
    &defs::INCADCZW,
    &defs::ADDRCRZW,
    &defs::SETADCXX,
    &defs::NOP,
    &defs::SEMINIT,
    &defs::SEMPOST,
    &defs::SEMGET,
    &defs::SETDVALID,
    &defs::GATESRCRST,
    &defs::wormhole::MOVD2A,
    &defs::MOVD2A,
    &defs::wormhole::MOVD2B,
    &defs::MOVD2B,
    &defs::wormhole::MOVB2A,
    &defs::MOVB2A,
    &defs::wormhole::MOVDBGA2D,
    &defs::MOVDBGA2D,
    &defs::ZEROSRC,
    &defs::wormhole::MOVA2D,
    &defs::MOVA2D,
    &defs::wormhole::MOVB2D,
    &defs::MOVB2D,
    &defs::wormhole::ELWMUL,
    &defs::ELWMUL,
    &defs::wormhole::ELWADD,
    &defs::ELWADD,
    &defs::wormhole::ELWSUB,
    &defs::ELWSUB,
    &defs::wormhole::GMPOOL,
    &defs::GMPOOL,
    &defs::wormhole::ZEROACC,
    &defs::ZEROACC,
    &defs::TRNSPSRCB,
    &defs::SHIFTXA,
    &defs::wormhole::SHIFTXB,
    &defs::SHIFTXB,
    &defs::CLREXPHIST,
    &defs::wormhole::MVMUL,
    &defs::MVMUL,
    &defs::wormhole::DOTPV,
    &defs::DOTPV,
    &defs::wormhole::GAPOOL,
    &defs::GAPOOL,
    &defs::CLEARDVALID,
    &defs::SETRWC,
    &defs::INCRWC,
    &defs::LOADIND,
    &defs::STOREIND_L1,
    &defs::STOREIND_MMIO,
    &defs::STOREIND_Src,
    &defs::LOADREG,
    &defs::STOREREG,
    &defs::FLUSHDMA,
    &defs::DMANOP,
    &defs::ADDDMAREG,
    &defs::ADDDMAREGi,
    &defs::SUBDMAREG,
    &defs::SUBDMAREGi,
    &defs::MULDMAREG,
    &defs::MULDMAREGi,
    &defs::BITWOPDMAREG,
    &defs::BITWOPDMAREGi,
    &defs::SHIFTDMAREG,
    &defs::SHIFTDMAREGi,
    &defs::CMPDMAREG,
    &defs::CMPDMAREGi,
    &defs::ATGETM,
    &defs::ATRELM,
    &defs::ATINCGET,
    &defs::ATINCGETPTR,
    &defs::wormhole::SFPLOAD,
    &defs::SFPLOAD,
    &defs::wormhole::SFPLOADMACRO,
    &defs::SFPLOADMACRO,
    &defs::wormhole::SFPSTORE,
    &defs::SFPSTORE,
    &defs::MOP,
    &defs::MOP_CFG,
    &defs::SFPLOADI,
    &defs::SFPIADD,
    &defs::SFPSWAP,
    &defs::SFPCONFIG,
    &defs::SFPMAD,
    &defs::SFPADD,
    &defs::SFPMUL,
    &defs::SFPLUT,
    &defs::SFPMULI,
    &defs::SFPADDI,
    &defs::SFPDIVP2,
    &defs::SFPEXEXP,
    &defs::SFPEXMAN,
    &defs::SFPSHFT,
    &defs::SFPSETCC,
    &defs::SFPMOV,
    &defs::SFPABS,
    &defs::wormhole::SFPAND,
    &defs::SFPAND,
    &defs::wormhole::SFPOR,
    &defs::SFPOR,
    &defs::SFPNOT,
    &defs::SFPLZ,
    &defs::SFPSETEXP,
    &defs::SFPSETMAN,
    &defs::wormhole::SFPPUSHC,
    &defs::SFPPUSHC,
    &defs::SFPPOPC,
    &defs::SFPSETSGN,
    &defs::SFPENCC,
    &defs::SFPCOMPC,
    &defs::SFPTRANSP,
    &defs::SFPXOR,
    &defs::wormhole::SFPSTOCHRND,
    &defs::wormhole::SFPSTOCHRNDi,
    &defs::SFPSTOCHRND,
    &defs::SFPSTOCHRNDi,
    &defs::SFPNOP,
    &defs::SFPCAST,
    &defs::SFPLE,
    &defs::SFPGT,
    &defs::SFPMUL24,
    &defs::SFPARECIP,
    &defs::UNPACR_Regular,
    &defs::UNPACR_IncrementContextCounter,
    &defs::UNPACR_FlushCache,
    &defs::UNPACR_NOP_OverlayClear0,
    &defs::UNPACR_NOP_OverlayClear3,
    &defs::wormhole::UNPACR_NOP_ZEROSRC,
    &defs::UNPACR_NOP_Nop,
    &defs::UNPACR_NOP_SETREG,
    &defs::wormhole::UNPACR_NOP_SETDVALID,
    &defs::UNPACR_NOP_SETDVALID,
    &defs::UNPACR_NOP_ZEROSRC,
];

/// The documented bit layout of each datum type in `Src` and `Dst`.
///
/// The coprocessor does not entirely follow IEEE 754, so conversions are
/// built against these rather than against assumptions.
pub mod datum {
    use super::*;

    /// `Src_TF32`, from `TensixTile/TensixCoprocessor/SrcASrcB.md`.
    pub static SRC_TF32: DatumLayout = DatumLayout::new(
        "Src_TF32",
        19,
        &[
            Field::new("Sign", 18, 1, false, None),
            Field::new("Mantissa", 8, 10, false, None),
            Field::new("Exponent", 0, 8, false, None),
        ],
        &[],
        "TensixTile/TensixCoprocessor/SrcASrcB.md",
    );

    /// `Src_BF16`, from `TensixTile/TensixCoprocessor/SrcASrcB.md`.
    pub static SRC_BF16: DatumLayout = DatumLayout::new(
        "Src_BF16",
        19,
        &[
            Field::new("Sign", 18, 1, false, None),
            Field::new("Mantissa", 11, 7, false, None),
            Field::new("Exponent", 0, 8, false, None),
        ],
        &[(Field::new("", 8, 3, false, None), 0)],
        "TensixTile/TensixCoprocessor/SrcASrcB.md",
    );

    /// `Src_FP16`, from `TensixTile/TensixCoprocessor/SrcASrcB.md`.
    pub static SRC_FP16: DatumLayout = DatumLayout::new(
        "Src_FP16",
        19,
        &[
            Field::new("Sign", 18, 1, false, None),
            Field::new("Mantissa", 8, 10, false, None),
            Field::new("Exponent", 0, 5, false, None),
        ],
        &[(Field::new("", 5, 3, false, None), 0)],
        "TensixTile/TensixCoprocessor/SrcASrcB.md",
    );

    /// `Src_INT8`, from `TensixTile/TensixCoprocessor/SrcASrcB.md`.
    pub static SRC_INT8: DatumLayout = DatumLayout::new(
        "Src_INT8",
        19,
        &[
            Field::new("Sign", 18, 1, false, None),
            Field::new("Magnitude", 8, 10, false, None),
            Field::new("Exponent", 0, 5, false, Some("16 or 0")),
        ],
        &[(Field::new("", 5, 3, false, None), 0)],
        "TensixTile/TensixCoprocessor/SrcASrcB.md",
    );

    /// `Src_INT16`, from `TensixTile/TensixCoprocessor/SrcASrcB.md`.
    pub static SRC_INT16: DatumLayout = DatumLayout::new(
        "Src_INT16",
        19,
        &[
            Field::new("Sign", 18, 1, false, None),
            Field::new("Magnitude", 11, 7, false, Some("high")),
            Field::new("Magnitude", 0, 8, false, Some("low")),
        ],
        &[(Field::new("", 8, 3, false, None), 0)],
        "TensixTile/TensixCoprocessor/SrcASrcB.md",
    );

    /// `Dst16_BF16`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST16_BF16: DatumLayout = DatumLayout::new(
        "Dst16_BF16",
        16,
        &[
            Field::new("Sign", 15, 1, false, None),
            Field::new("Mantissa", 8, 7, false, None),
            Field::new("Exponent", 0, 8, false, None),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `Dst16_FP16`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST16_FP16: DatumLayout = DatumLayout::new(
        "Dst16_FP16",
        16,
        &[
            Field::new("Sign", 15, 1, false, None),
            Field::new("Mantissa", 5, 10, false, None),
            Field::new("Exponent", 0, 5, false, None),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `Dst16_INT8`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST16_INT8: DatumLayout = DatumLayout::new(
        "Dst16_INT8",
        16,
        &[
            Field::new("Sign", 15, 1, false, None),
            Field::new("Magnitude", 5, 10, false, None),
            Field::new("Exponent", 0, 5, false, Some("16 or 0")),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `Dst16_INT16`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST16_INT16: DatumLayout = DatumLayout::new(
        "Dst16_INT16",
        16,
        &[
            Field::new("Sign", 15, 1, false, None),
            Field::new("Magnitude", 0, 15, false, None),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `Dst32_FP32`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST32_FP32: DatumLayout = DatumLayout::new(
        "Dst32_FP32",
        32,
        &[
            Field::new("Sign", 31, 1, false, None),
            Field::new("Mantissa", 24, 7, false, Some("high")),
            Field::new("Exponent", 16, 8, false, None),
            Field::new("Mantissa", 0, 16, false, Some("low")),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `Dst32_INT32`, from `TensixTile/TensixCoprocessor/Dst.md`.
    pub static DST32_INT32: DatumLayout = DatumLayout::new(
        "Dst32_INT32",
        32,
        &[
            Field::new("Sign", 31, 1, false, None),
            Field::new("Magnitude", 24, 7, false, Some("middle")),
            Field::new("Magnitude", 16, 8, false, Some("high")),
            Field::new("Magnitude", 0, 16, false, Some("low")),
        ],
        &[],
        "TensixTile/TensixCoprocessor/Dst.md",
    );

    /// `NOC_AT_LEN_BE_Increment`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_INCREMENT: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_Increment",
        32,
        &[
            Field::new("IntWidth", 2, 5, false, None),
            Field::new("Ofs", 0, 2, false, None),
        ],
        &[(Field::new("", 12, 4, false, None), 1)],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_CAS`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_CAS: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_CAS",
        32,
        &[
            Field::new("SetVal", 6, 4, false, None),
            Field::new("CmpVal", 2, 4, false, None),
            Field::new("Ofs", 0, 2, false, None),
        ],
        &[(Field::new("", 12, 4, false, None), 4)],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_SwapMask`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_SWAPMASK: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_SwapMask",
        32,
        &[Field::new("Mask", 2, 8, false, None)],
        &[(Field::new("", 12, 4, false, None), 3)],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_SwapIndex6`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_SWAPINDEX6: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_SwapIndex6",
        32,
        &[Field::new("Ofs", 0, 2, false, None)],
        &[
            (Field::new("", 2, 1, false, None), 1),
            (Field::new("", 12, 4, false, None), 6),
        ],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_SwapIndex7`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_SWAPINDEX7: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_SwapIndex7",
        32,
        &[Field::new("Ofs", 2, 2, false, None)],
        &[(Field::new("", 12, 4, false, None), 7)],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_SwapIndex10`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_SWAPINDEX10: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_SwapIndex10",
        32,
        &[Field::new("Ofs", 0, 2, false, None)],
        &[
            (Field::new("", 8, 4, false, None), 3),
            (Field::new("", 12, 4, false, None), 10),
        ],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_Zaamo`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_ZAAMO: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_Zaamo",
        32,
        &[
            Field::new("Op", 8, 3, false, None),
            Field::new("Ofs", 0, 2, false, None),
        ],
        &[
            (Field::new("", 11, 1, false, None), 1),
            (Field::new("", 12, 4, false, None), 10),
        ],
        "WormholeB0/NoC/Atomics.md",
    );

    /// `NOC_AT_LEN_BE_Acc`, from `WormholeB0/NoC/Atomics.md`.
    pub static NOC_AT_LEN_BE_ACC: DatumLayout = DatumLayout::new(
        "NOC_AT_LEN_BE_Acc",
        32,
        &[Field::new("Fmt", 0, 4, false, None)],
        &[(Field::new("", 12, 4, false, None), 9)],
        "WormholeB0/NoC/Atomics.md",
    );
}

/// Every datum layout, for table-wide checks.
pub static ALL_LAYOUTS: &[&DatumLayout] = &[
    &datum::SRC_TF32,
    &datum::SRC_BF16,
    &datum::SRC_FP16,
    &datum::SRC_INT8,
    &datum::SRC_INT16,
    &datum::DST16_BF16,
    &datum::DST16_FP16,
    &datum::DST16_INT8,
    &datum::DST16_INT16,
    &datum::DST32_FP32,
    &datum::DST32_INT32,
    &datum::NOC_AT_LEN_BE_INCREMENT,
    &datum::NOC_AT_LEN_BE_CAS,
    &datum::NOC_AT_LEN_BE_SWAPMASK,
    &datum::NOC_AT_LEN_BE_SWAPINDEX6,
    &datum::NOC_AT_LEN_BE_SWAPINDEX7,
    &datum::NOC_AT_LEN_BE_SWAPINDEX10,
    &datum::NOC_AT_LEN_BE_ZAAMO,
    &datum::NOC_AT_LEN_BE_ACC,
];

/// `$value` as an operand of its field's width, or the refusal of the encoder it is in.
macro_rules! fitted {
    ($def:expr, $field:literal, $value:expr) => {
        match $def.operand($field, $value) {
            Ok(operand) => operand,
            Err(e) => return Err(e),
        }
    };
}

/// One encoder per instruction, taking its operands from the high bits of
/// the word down — the order the specification lists them in — as plain words, and
/// refusing one that does not fit its field. [`typed`] has the encoders that cannot refuse.
pub mod encode {
    use super::*;

    /// `ATCAS`.
    pub const fn atcas(
        set_val: u32,
        cmp_val: u32,
        ofs: u32,
        addr_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let set_val = fitted!(defs::ATCAS, 0, set_val);
        let cmp_val = fitted!(defs::ATCAS, 1, cmp_val);
        let ofs = fitted!(defs::ATCAS, 2, ofs);
        let addr_reg = fitted!(defs::ATCAS, 3, addr_reg);
        Ok(typed::atcas(set_val, cmp_val, ofs, addr_reg))
    }

    /// `ATSWAP`.
    pub const fn atswap(
        single_data_reg: u32,
        mask: u32,
        data_reg: u32,
        addr_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let single_data_reg = fitted!(defs::ATSWAP, 0, single_data_reg);
        let mask = fitted!(defs::ATSWAP, 1, mask);
        let data_reg = fitted!(defs::ATSWAP, 2, data_reg);
        let addr_reg = fitted!(defs::ATSWAP, 3, addr_reg);
        Ok(typed::atswap(single_data_reg, mask, data_reg, addr_reg))
    }

    /// `RMWCIB0`.
    pub const fn rmwcib0(
        mask: u32,
        new_value: u32,
        index4: u32,
    ) -> Result<Instruction, EncodeError> {
        let mask = fitted!(defs::RMWCIB0, 0, mask);
        let new_value = fitted!(defs::RMWCIB0, 1, new_value);
        let index4 = fitted!(defs::RMWCIB0, 2, index4);
        Ok(typed::rmwcib0(mask, new_value, index4))
    }

    /// `RMWCIB1`.
    pub const fn rmwcib1(
        mask: u32,
        new_value: u32,
        index4: u32,
    ) -> Result<Instruction, EncodeError> {
        let mask = fitted!(defs::RMWCIB1, 0, mask);
        let new_value = fitted!(defs::RMWCIB1, 1, new_value);
        let index4 = fitted!(defs::RMWCIB1, 2, index4);
        Ok(typed::rmwcib1(mask, new_value, index4))
    }

    /// `RMWCIB2`.
    pub const fn rmwcib2(
        mask: u32,
        new_value: u32,
        index4: u32,
    ) -> Result<Instruction, EncodeError> {
        let mask = fitted!(defs::RMWCIB2, 0, mask);
        let new_value = fitted!(defs::RMWCIB2, 1, new_value);
        let index4 = fitted!(defs::RMWCIB2, 2, index4);
        Ok(typed::rmwcib2(mask, new_value, index4))
    }

    /// `RMWCIB3`.
    pub const fn rmwcib3(
        mask: u32,
        new_value: u32,
        index4: u32,
    ) -> Result<Instruction, EncodeError> {
        let mask = fitted!(defs::RMWCIB3, 0, mask);
        let new_value = fitted!(defs::RMWCIB3, 1, new_value);
        let index4 = fitted!(defs::RMWCIB3, 2, index4);
        Ok(typed::rmwcib3(mask, new_value, index4))
    }

    /// `SETDMAREG_Immediate`.
    pub const fn setdmareg_immediate(
        new_value: u32,
        result_half_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let new_value = fitted!(defs::SETDMAREG_Immediate, 0, new_value);
        let result_half_reg = fitted!(defs::SETDMAREG_Immediate, 1, result_half_reg);
        Ok(typed::setdmareg_immediate(new_value, result_half_reg))
    }

    /// `SETDMAREG_Special`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `SetdmaregSpecial::ZERO.result_size(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct SetdmaregSpecial {
        result_size: u32,
        which_packers: u32,
        input_source: u32,
        input_half_reg: u32,
        result_half_reg: u32,
    }

    impl SetdmaregSpecial {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = SetdmaregSpecial {
            result_size: 0,
            which_packers: 0,
            input_source: 0,
            input_half_reg: 0,
            result_half_reg: 0,
        };

        pub const fn result_size(mut self, value: u32) -> Self {
            self.result_size = value;
            self
        }

        pub const fn which_packers(mut self, value: u32) -> Self {
            self.which_packers = value;
            self
        }

        pub const fn input_source(mut self, value: u32) -> Self {
            self.input_source = value;
            self
        }

        pub const fn input_half_reg(mut self, value: u32) -> Self {
            self.input_half_reg = value;
            self
        }

        pub const fn result_half_reg(mut self, value: u32) -> Self {
            self.result_half_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::SetdmaregSpecial, EncodeError> {
            Ok(typed::SetdmaregSpecial {
                result_size: fitted!(defs::SETDMAREG_Special, 0, self.result_size),
                which_packers: fitted!(defs::SETDMAREG_Special, 1, self.which_packers),
                input_source: fitted!(defs::SETDMAREG_Special, 2, self.input_source),
                input_half_reg: fitted!(defs::SETDMAREG_Special, 3, self.input_half_reg),
                result_half_reg: fitted!(defs::SETDMAREG_Special, 4, self.result_half_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `STALLWAIT_BH`.
    pub const fn stallwait(
        block_mask: u32,
        condition_mask: u32,
    ) -> Result<Instruction, EncodeError> {
        let block_mask = fitted!(defs::STALLWAIT, 0, block_mask);
        let condition_mask = fitted!(defs::STALLWAIT, 1, condition_mask);
        Ok(typed::stallwait(block_mask, condition_mask))
    }

    /// `SEMWAIT`.
    pub const fn semwait(
        block_mask: u32,
        semaphore_mask: u32,
        condition_mask: u32,
    ) -> Result<Instruction, EncodeError> {
        let block_mask = fitted!(defs::SEMWAIT, 0, block_mask);
        let semaphore_mask = fitted!(defs::SEMWAIT, 1, semaphore_mask);
        let condition_mask = fitted!(defs::SEMWAIT, 2, condition_mask);
        Ok(typed::semwait(block_mask, semaphore_mask, condition_mask))
    }

    /// `STREAMWAIT`.
    pub const fn streamwait(
        block_mask: u32,
        target_value_lo: u32,
        condition_index: u32,
        stream_select: u32,
    ) -> Result<Instruction, EncodeError> {
        let block_mask = fitted!(defs::STREAMWAIT, 0, block_mask);
        let target_value_lo = fitted!(defs::STREAMWAIT, 1, target_value_lo);
        let condition_index = fitted!(defs::STREAMWAIT, 2, condition_index);
        let stream_select = fitted!(defs::STREAMWAIT, 3, stream_select);
        Ok(typed::streamwait(
            block_mask,
            target_value_lo,
            condition_index,
            stream_select,
        ))
    }

    /// `REPLAY`.
    pub const fn replay(
        index: u32,
        count: u32,
        exec: u32,
        load: u32,
    ) -> Result<Instruction, EncodeError> {
        let index = fitted!(defs::REPLAY, 0, index);
        let count = fitted!(defs::REPLAY, 1, count);
        let exec = fitted!(defs::REPLAY, 2, exec);
        let load = fitted!(defs::REPLAY, 3, load);
        Ok(typed::replay(index, count, exec, load))
    }

    /// `PACR_BH`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Pacr::ZERO.cfg_context(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Pacr {
        cfg_context: u32,
        row_pad_zero: u32,
        dst_access_mode: u32,
        addr_mod: u32,
        addr_cnt_context: u32,
        zero_write: u32,
        read_intf_sel: u32,
        ovrd_thread_id: u32,
        concat: u32,
        ctxt_ctrl: u32,
        flush: u32,
        last: u32,
    }

    impl Pacr {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Pacr {
            cfg_context: 0,
            row_pad_zero: 0,
            dst_access_mode: 0,
            addr_mod: 0,
            addr_cnt_context: 0,
            zero_write: 0,
            read_intf_sel: 0,
            ovrd_thread_id: 0,
            concat: 0,
            ctxt_ctrl: 0,
            flush: 0,
            last: 0,
        };

        pub const fn cfg_context(mut self, value: u32) -> Self {
            self.cfg_context = value;
            self
        }

        pub const fn row_pad_zero(mut self, value: u32) -> Self {
            self.row_pad_zero = value;
            self
        }

        pub const fn dst_access_mode(mut self, value: u32) -> Self {
            self.dst_access_mode = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn addr_cnt_context(mut self, value: u32) -> Self {
            self.addr_cnt_context = value;
            self
        }

        pub const fn zero_write(mut self, value: u32) -> Self {
            self.zero_write = value;
            self
        }

        pub const fn read_intf_sel(mut self, value: u32) -> Self {
            self.read_intf_sel = value;
            self
        }

        pub const fn ovrd_thread_id(mut self, value: u32) -> Self {
            self.ovrd_thread_id = value;
            self
        }

        pub const fn concat(mut self, value: u32) -> Self {
            self.concat = value;
            self
        }

        pub const fn ctxt_ctrl(mut self, value: u32) -> Self {
            self.ctxt_ctrl = value;
            self
        }

        pub const fn flush(mut self, value: u32) -> Self {
            self.flush = value;
            self
        }

        pub const fn last(mut self, value: u32) -> Self {
            self.last = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Pacr, EncodeError> {
            Ok(typed::Pacr {
                cfg_context: fitted!(defs::PACR, 0, self.cfg_context),
                row_pad_zero: fitted!(defs::PACR, 1, self.row_pad_zero),
                dst_access_mode: fitted!(defs::PACR, 2, self.dst_access_mode),
                addr_mod: fitted!(defs::PACR, 3, self.addr_mod),
                addr_cnt_context: fitted!(defs::PACR, 4, self.addr_cnt_context),
                zero_write: fitted!(defs::PACR, 5, self.zero_write),
                read_intf_sel: fitted!(defs::PACR, 6, self.read_intf_sel),
                ovrd_thread_id: fitted!(defs::PACR, 7, self.ovrd_thread_id),
                concat: fitted!(defs::PACR, 8, self.concat),
                ctxt_ctrl: fitted!(defs::PACR, 9, self.ctxt_ctrl),
                flush: fitted!(defs::PACR, 10, self.flush),
                last: fitted!(defs::PACR, 11, self.last),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `PACR_SETREG`.
    pub const fn pacr_setreg(
        addr_sel: u32,
        value10: u32,
        addr_mid: u32,
    ) -> Result<Instruction, EncodeError> {
        let addr_sel = fitted!(defs::PACR_SETREG, 0, addr_sel);
        let value10 = fitted!(defs::PACR_SETREG, 1, value10);
        let addr_mid = fitted!(defs::PACR_SETREG, 2, addr_mid);
        Ok(typed::pacr_setreg(addr_sel, value10, addr_mid))
    }

    /// `SFPSHFT2`.
    pub const fn sfpshft2(
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let vb = fitted!(defs::SFPSHFT2, 0, vb);
        let vc = fitted!(defs::SFPSHFT2, 1, vc);
        let vd = fitted!(defs::SFPSHFT2, 2, vd);
        let mod1 = fitted!(defs::SFPSHFT2, 3, mod1);
        Ok(typed::sfpshft2(vb, vc, vd, mod1))
    }

    /// `SFPSHFT2b`.
    pub const fn sfpshft2b(imm12: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let imm12 = fitted!(defs::SFPSHFT2b, 0, imm12);
        let vd = fitted!(defs::SFPSHFT2b, 1, vd);
        let mod1 = fitted!(defs::SFPSHFT2b, 2, mod1);
        Ok(typed::sfpshft2b(imm12, vd, mod1))
    }

    /// `SFPLUTFP32_BH`.
    pub const fn sfplutfp32(
        mod1_mirror: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let mod1_mirror = fitted!(defs::SFPLUTFP32, 0, mod1_mirror);
        let vd = fitted!(defs::SFPLUTFP32, 1, vd);
        let mod1 = fitted!(defs::SFPLUTFP32, 2, mod1);
        Ok(typed::sfplutfp32(mod1_mirror, vd, mod1))
    }

    /// `REG2FLOP_Configuration`.
    pub const fn reg2_flop_configuration(
        size_sel: u32,
        th_con_cfg_index: u32,
        input_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let size_sel = fitted!(defs::REG2FLOP_Configuration, 0, size_sel);
        let th_con_cfg_index = fitted!(defs::REG2FLOP_Configuration, 1, th_con_cfg_index);
        let input_reg = fitted!(defs::REG2FLOP_Configuration, 2, input_reg);
        Ok(typed::reg2_flop_configuration(
            size_sel,
            th_con_cfg_index,
            input_reg,
        ))
    }

    /// `REG2FLOP_ADC`, built field by field.
    ///
    /// 9 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Reg2FlopAdc::ZERO.size_sel(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Reg2FlopAdc {
        size_sel: u32,
        override_thread: u32,
        shift8: u32,
        thread_sel: u32,
        channel: u32,
        adc_sel: u32,
        cr: u32,
        xyzw: u32,
        input_reg: u32,
    }

    impl Reg2FlopAdc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Reg2FlopAdc {
            size_sel: 0,
            override_thread: 0,
            shift8: 0,
            thread_sel: 0,
            channel: 0,
            adc_sel: 0,
            cr: 0,
            xyzw: 0,
            input_reg: 0,
        };

        pub const fn size_sel(mut self, value: u32) -> Self {
            self.size_sel = value;
            self
        }

        pub const fn override_thread(mut self, value: u32) -> Self {
            self.override_thread = value;
            self
        }

        pub const fn shift8(mut self, value: u32) -> Self {
            self.shift8 = value;
            self
        }

        pub const fn thread_sel(mut self, value: u32) -> Self {
            self.thread_sel = value;
            self
        }

        pub const fn channel(mut self, value: u32) -> Self {
            self.channel = value;
            self
        }

        pub const fn adc_sel(mut self, value: u32) -> Self {
            self.adc_sel = value;
            self
        }

        pub const fn cr(mut self, value: u32) -> Self {
            self.cr = value;
            self
        }

        pub const fn xyzw(mut self, value: u32) -> Self {
            self.xyzw = value;
            self
        }

        pub const fn input_reg(mut self, value: u32) -> Self {
            self.input_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Reg2FlopAdc, EncodeError> {
            Ok(typed::Reg2FlopAdc {
                size_sel: fitted!(defs::REG2FLOP_ADC, 0, self.size_sel),
                override_thread: fitted!(defs::REG2FLOP_ADC, 1, self.override_thread),
                shift8: fitted!(defs::REG2FLOP_ADC, 2, self.shift8),
                thread_sel: fitted!(defs::REG2FLOP_ADC, 3, self.thread_sel),
                channel: fitted!(defs::REG2FLOP_ADC, 4, self.channel),
                adc_sel: fitted!(defs::REG2FLOP_ADC, 5, self.adc_sel),
                cr: fitted!(defs::REG2FLOP_ADC, 6, self.cr),
                xyzw: fitted!(defs::REG2FLOP_ADC, 7, self.xyzw),
                input_reg: fitted!(defs::REG2FLOP_ADC, 8, self.input_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `XMOV`.
    pub const fn xmov() -> Result<Instruction, EncodeError> {
        Ok(typed::xmov())
    }

    /// `WRCFG`.
    pub const fn wrcfg(
        input_reg: u32,
        is128_bit: u32,
        cfg_index: u32,
    ) -> Result<Instruction, EncodeError> {
        let input_reg = fitted!(defs::WRCFG, 0, input_reg);
        let is128_bit = fitted!(defs::WRCFG, 1, is128_bit);
        let cfg_index = fitted!(defs::WRCFG, 2, cfg_index);
        Ok(typed::wrcfg(input_reg, is128_bit, cfg_index))
    }

    /// `RDCFG`.
    pub const fn rdcfg(result_reg: u32, cfg_index: u32) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::RDCFG, 0, result_reg);
        let cfg_index = fitted!(defs::RDCFG, 1, cfg_index);
        Ok(typed::rdcfg(result_reg, cfg_index))
    }

    /// `SETC16`.
    pub const fn setc16(cfg_index: u32, new_value: u32) -> Result<Instruction, EncodeError> {
        let cfg_index = fitted!(defs::SETC16, 0, cfg_index);
        let new_value = fitted!(defs::SETC16, 1, new_value);
        Ok(typed::setc16(cfg_index, new_value))
    }

    /// `STREAMWRCFG`.
    pub const fn streamwrcfg(
        stream_select: u32,
        reg_index: u32,
        cfg_index: u32,
    ) -> Result<Instruction, EncodeError> {
        let stream_select = fitted!(defs::STREAMWRCFG, 0, stream_select);
        let reg_index = fitted!(defs::STREAMWRCFG, 1, reg_index);
        let cfg_index = fitted!(defs::STREAMWRCFG, 2, cfg_index);
        Ok(typed::streamwrcfg(stream_select, reg_index, cfg_index))
    }

    /// `CFGSHIFTMASK`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Cfgshiftmask::ZERO.mask_mode(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Cfgshiftmask {
        mask_mode: u32,
        alu_mode: u32,
        mask_width: u32,
        rotate_amt: u32,
        scratch_index: u32,
        cfg_index: u32,
    }

    impl Cfgshiftmask {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Cfgshiftmask {
            mask_mode: 0,
            alu_mode: 0,
            mask_width: 0,
            rotate_amt: 0,
            scratch_index: 0,
            cfg_index: 0,
        };

        pub const fn mask_mode(mut self, value: u32) -> Self {
            self.mask_mode = value;
            self
        }

        pub const fn alu_mode(mut self, value: u32) -> Self {
            self.alu_mode = value;
            self
        }

        pub const fn mask_width(mut self, value: u32) -> Self {
            self.mask_width = value;
            self
        }

        pub const fn rotate_amt(mut self, value: u32) -> Self {
            self.rotate_amt = value;
            self
        }

        pub const fn scratch_index(mut self, value: u32) -> Self {
            self.scratch_index = value;
            self
        }

        pub const fn cfg_index(mut self, value: u32) -> Self {
            self.cfg_index = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Cfgshiftmask, EncodeError> {
            Ok(typed::Cfgshiftmask {
                mask_mode: fitted!(defs::CFGSHIFTMASK, 0, self.mask_mode),
                alu_mode: fitted!(defs::CFGSHIFTMASK, 1, self.alu_mode),
                mask_width: fitted!(defs::CFGSHIFTMASK, 2, self.mask_width),
                rotate_amt: fitted!(defs::CFGSHIFTMASK, 3, self.rotate_amt),
                scratch_index: fitted!(defs::CFGSHIFTMASK, 4, self.scratch_index),
                cfg_index: fitted!(defs::CFGSHIFTMASK, 5, self.cfg_index),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SETADC`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Setadc::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadc {
        pk: u32,
        u1: u32,
        u0: u32,
        channel: u32,
        xyzw: u32,
        new_value: u32,
    }

    impl Setadc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadc {
            pk: 0,
            u1: 0,
            u0: 0,
            channel: 0,
            xyzw: 0,
            new_value: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn channel(mut self, value: u32) -> Self {
            self.channel = value;
            self
        }

        pub const fn xyzw(mut self, value: u32) -> Self {
            self.xyzw = value;
            self
        }

        pub const fn new_value(mut self, value: u32) -> Self {
            self.new_value = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Setadc, EncodeError> {
            Ok(typed::Setadc {
                pk: fitted!(defs::SETADC, 0, self.pk),
                u1: fitted!(defs::SETADC, 1, self.u1),
                u0: fitted!(defs::SETADC, 2, self.u0),
                channel: fitted!(defs::SETADC, 3, self.channel),
                xyzw: fitted!(defs::SETADC, 4, self.xyzw),
                new_value: fitted!(defs::SETADC, 5, self.new_value),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SETADCXY`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Setadcxy::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadcxy {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        y1_val: u32,
        x1_val: u32,
        y0_val: u32,
        x0_val: u32,
        y1: u32,
        x1: u32,
        y0: u32,
        x0: u32,
    }

    impl Setadcxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadcxy {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            y1_val: 0,
            x1_val: 0,
            y0_val: 0,
            x0_val: 0,
            y1: 0,
            x1: 0,
            y0: 0,
            x0: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn y1_val(mut self, value: u32) -> Self {
            self.y1_val = value;
            self
        }

        pub const fn x1_val(mut self, value: u32) -> Self {
            self.x1_val = value;
            self
        }

        pub const fn y0_val(mut self, value: u32) -> Self {
            self.y0_val = value;
            self
        }

        pub const fn x0_val(mut self, value: u32) -> Self {
            self.x0_val = value;
            self
        }

        pub const fn y1(mut self, value: u32) -> Self {
            self.y1 = value;
            self
        }

        pub const fn x1(mut self, value: u32) -> Self {
            self.x1 = value;
            self
        }

        pub const fn y0(mut self, value: u32) -> Self {
            self.y0 = value;
            self
        }

        pub const fn x0(mut self, value: u32) -> Self {
            self.x0 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Setadcxy, EncodeError> {
            Ok(typed::Setadcxy {
                pk: fitted!(defs::SETADCXY, 0, self.pk),
                u1: fitted!(defs::SETADCXY, 1, self.u1),
                u0: fitted!(defs::SETADCXY, 2, self.u0),
                thread_override: fitted!(defs::SETADCXY, 3, self.thread_override),
                y1_val: fitted!(defs::SETADCXY, 4, self.y1_val),
                x1_val: fitted!(defs::SETADCXY, 5, self.x1_val),
                y0_val: fitted!(defs::SETADCXY, 6, self.y0_val),
                x0_val: fitted!(defs::SETADCXY, 7, self.x0_val),
                y1: fitted!(defs::SETADCXY, 8, self.y1),
                x1: fitted!(defs::SETADCXY, 9, self.x1),
                y0: fitted!(defs::SETADCXY, 10, self.y0),
                x0: fitted!(defs::SETADCXY, 11, self.x0),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `INCADCXY`, built field by field.
    ///
    /// 8 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Incadcxy::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incadcxy {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        y1_inc: u32,
        x1_inc: u32,
        y0_inc: u32,
        x0_inc: u32,
    }

    impl Incadcxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incadcxy {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            y1_inc: 0,
            x1_inc: 0,
            y0_inc: 0,
            x0_inc: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn y1_inc(mut self, value: u32) -> Self {
            self.y1_inc = value;
            self
        }

        pub const fn x1_inc(mut self, value: u32) -> Self {
            self.x1_inc = value;
            self
        }

        pub const fn y0_inc(mut self, value: u32) -> Self {
            self.y0_inc = value;
            self
        }

        pub const fn x0_inc(mut self, value: u32) -> Self {
            self.x0_inc = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Incadcxy, EncodeError> {
            Ok(typed::Incadcxy {
                pk: fitted!(defs::INCADCXY, 0, self.pk),
                u1: fitted!(defs::INCADCXY, 1, self.u1),
                u0: fitted!(defs::INCADCXY, 2, self.u0),
                thread_override: fitted!(defs::INCADCXY, 3, self.thread_override),
                y1_inc: fitted!(defs::INCADCXY, 4, self.y1_inc),
                x1_inc: fitted!(defs::INCADCXY, 5, self.x1_inc),
                y0_inc: fitted!(defs::INCADCXY, 6, self.y0_inc),
                x0_inc: fitted!(defs::INCADCXY, 7, self.x0_inc),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ADDRCRXY`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Addrcrxy::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Addrcrxy {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        y1_inc: u32,
        x1_inc: u32,
        y0_inc: u32,
        x0_inc: u32,
        y1: u32,
        x1: u32,
        y0: u32,
        x0: u32,
    }

    impl Addrcrxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Addrcrxy {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            y1_inc: 0,
            x1_inc: 0,
            y0_inc: 0,
            x0_inc: 0,
            y1: 0,
            x1: 0,
            y0: 0,
            x0: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn y1_inc(mut self, value: u32) -> Self {
            self.y1_inc = value;
            self
        }

        pub const fn x1_inc(mut self, value: u32) -> Self {
            self.x1_inc = value;
            self
        }

        pub const fn y0_inc(mut self, value: u32) -> Self {
            self.y0_inc = value;
            self
        }

        pub const fn x0_inc(mut self, value: u32) -> Self {
            self.x0_inc = value;
            self
        }

        pub const fn y1(mut self, value: u32) -> Self {
            self.y1 = value;
            self
        }

        pub const fn x1(mut self, value: u32) -> Self {
            self.x1 = value;
            self
        }

        pub const fn y0(mut self, value: u32) -> Self {
            self.y0 = value;
            self
        }

        pub const fn x0(mut self, value: u32) -> Self {
            self.x0 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Addrcrxy, EncodeError> {
            Ok(typed::Addrcrxy {
                pk: fitted!(defs::ADDRCRXY, 0, self.pk),
                u1: fitted!(defs::ADDRCRXY, 1, self.u1),
                u0: fitted!(defs::ADDRCRXY, 2, self.u0),
                thread_override: fitted!(defs::ADDRCRXY, 3, self.thread_override),
                y1_inc: fitted!(defs::ADDRCRXY, 4, self.y1_inc),
                x1_inc: fitted!(defs::ADDRCRXY, 5, self.x1_inc),
                y0_inc: fitted!(defs::ADDRCRXY, 6, self.y0_inc),
                x0_inc: fitted!(defs::ADDRCRXY, 7, self.x0_inc),
                y1: fitted!(defs::ADDRCRXY, 8, self.y1),
                x1: fitted!(defs::ADDRCRXY, 9, self.x1),
                y0: fitted!(defs::ADDRCRXY, 10, self.y0),
                x0: fitted!(defs::ADDRCRXY, 11, self.x0),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SETADCZW`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Setadczw::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadczw {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        w1_val: u32,
        z1_val: u32,
        w0_val: u32,
        z0_val: u32,
        w1: u32,
        z1: u32,
        w0: u32,
        z0: u32,
    }

    impl Setadczw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadczw {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            w1_val: 0,
            z1_val: 0,
            w0_val: 0,
            z0_val: 0,
            w1: 0,
            z1: 0,
            w0: 0,
            z0: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn w1_val(mut self, value: u32) -> Self {
            self.w1_val = value;
            self
        }

        pub const fn z1_val(mut self, value: u32) -> Self {
            self.z1_val = value;
            self
        }

        pub const fn w0_val(mut self, value: u32) -> Self {
            self.w0_val = value;
            self
        }

        pub const fn z0_val(mut self, value: u32) -> Self {
            self.z0_val = value;
            self
        }

        pub const fn w1(mut self, value: u32) -> Self {
            self.w1 = value;
            self
        }

        pub const fn z1(mut self, value: u32) -> Self {
            self.z1 = value;
            self
        }

        pub const fn w0(mut self, value: u32) -> Self {
            self.w0 = value;
            self
        }

        pub const fn z0(mut self, value: u32) -> Self {
            self.z0 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Setadczw, EncodeError> {
            Ok(typed::Setadczw {
                pk: fitted!(defs::SETADCZW, 0, self.pk),
                u1: fitted!(defs::SETADCZW, 1, self.u1),
                u0: fitted!(defs::SETADCZW, 2, self.u0),
                thread_override: fitted!(defs::SETADCZW, 3, self.thread_override),
                w1_val: fitted!(defs::SETADCZW, 4, self.w1_val),
                z1_val: fitted!(defs::SETADCZW, 5, self.z1_val),
                w0_val: fitted!(defs::SETADCZW, 6, self.w0_val),
                z0_val: fitted!(defs::SETADCZW, 7, self.z0_val),
                w1: fitted!(defs::SETADCZW, 8, self.w1),
                z1: fitted!(defs::SETADCZW, 9, self.z1),
                w0: fitted!(defs::SETADCZW, 10, self.w0),
                z0: fitted!(defs::SETADCZW, 11, self.z0),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `RESOURCEDECL`.
    pub const fn resourcedecl(
        linger_time: u32,
        resources: u32,
        op_class: u32,
    ) -> Result<Instruction, EncodeError> {
        let linger_time = fitted!(defs::RESOURCEDECL, 0, linger_time);
        let resources = fitted!(defs::RESOURCEDECL, 1, resources);
        let op_class = fitted!(defs::RESOURCEDECL, 2, op_class);
        Ok(typed::resourcedecl(linger_time, resources, op_class))
    }

    /// `INCADCZW`, built field by field.
    ///
    /// 8 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Incadczw::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incadczw {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        w1_inc: u32,
        z1_inc: u32,
        w0_inc: u32,
        z0_inc: u32,
    }

    impl Incadczw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incadczw {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            w1_inc: 0,
            z1_inc: 0,
            w0_inc: 0,
            z0_inc: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn w1_inc(mut self, value: u32) -> Self {
            self.w1_inc = value;
            self
        }

        pub const fn z1_inc(mut self, value: u32) -> Self {
            self.z1_inc = value;
            self
        }

        pub const fn w0_inc(mut self, value: u32) -> Self {
            self.w0_inc = value;
            self
        }

        pub const fn z0_inc(mut self, value: u32) -> Self {
            self.z0_inc = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Incadczw, EncodeError> {
            Ok(typed::Incadczw {
                pk: fitted!(defs::INCADCZW, 0, self.pk),
                u1: fitted!(defs::INCADCZW, 1, self.u1),
                u0: fitted!(defs::INCADCZW, 2, self.u0),
                thread_override: fitted!(defs::INCADCZW, 3, self.thread_override),
                w1_inc: fitted!(defs::INCADCZW, 4, self.w1_inc),
                z1_inc: fitted!(defs::INCADCZW, 5, self.z1_inc),
                w0_inc: fitted!(defs::INCADCZW, 6, self.w0_inc),
                z0_inc: fitted!(defs::INCADCZW, 7, self.z0_inc),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ADDRCRZW`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Addrcrzw::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Addrcrzw {
        pk: u32,
        u1: u32,
        u0: u32,
        thread_override: u32,
        w1_inc: u32,
        z1_inc: u32,
        w0_inc: u32,
        z0_inc: u32,
        w1: u32,
        z1: u32,
        w0: u32,
        z0: u32,
    }

    impl Addrcrzw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Addrcrzw {
            pk: 0,
            u1: 0,
            u0: 0,
            thread_override: 0,
            w1_inc: 0,
            z1_inc: 0,
            w0_inc: 0,
            z0_inc: 0,
            w1: 0,
            z1: 0,
            w0: 0,
            z0: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn thread_override(mut self, value: u32) -> Self {
            self.thread_override = value;
            self
        }

        pub const fn w1_inc(mut self, value: u32) -> Self {
            self.w1_inc = value;
            self
        }

        pub const fn z1_inc(mut self, value: u32) -> Self {
            self.z1_inc = value;
            self
        }

        pub const fn w0_inc(mut self, value: u32) -> Self {
            self.w0_inc = value;
            self
        }

        pub const fn z0_inc(mut self, value: u32) -> Self {
            self.z0_inc = value;
            self
        }

        pub const fn w1(mut self, value: u32) -> Self {
            self.w1 = value;
            self
        }

        pub const fn z1(mut self, value: u32) -> Self {
            self.z1 = value;
            self
        }

        pub const fn w0(mut self, value: u32) -> Self {
            self.w0 = value;
            self
        }

        pub const fn z0(mut self, value: u32) -> Self {
            self.z0 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Addrcrzw, EncodeError> {
            Ok(typed::Addrcrzw {
                pk: fitted!(defs::ADDRCRZW, 0, self.pk),
                u1: fitted!(defs::ADDRCRZW, 1, self.u1),
                u0: fitted!(defs::ADDRCRZW, 2, self.u0),
                thread_override: fitted!(defs::ADDRCRZW, 3, self.thread_override),
                w1_inc: fitted!(defs::ADDRCRZW, 4, self.w1_inc),
                z1_inc: fitted!(defs::ADDRCRZW, 5, self.z1_inc),
                w0_inc: fitted!(defs::ADDRCRZW, 6, self.w0_inc),
                z0_inc: fitted!(defs::ADDRCRZW, 7, self.z0_inc),
                w1: fitted!(defs::ADDRCRZW, 8, self.w1),
                z1: fitted!(defs::ADDRCRZW, 9, self.z1),
                w0: fitted!(defs::ADDRCRZW, 10, self.w0),
                z0: fitted!(defs::ADDRCRZW, 11, self.z0),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SETADCXX`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Setadcxx::ZERO.pk(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadcxx {
        pk: u32,
        u1: u32,
        u0: u32,
        x1_val: u32,
        x0_val: u32,
    }

    impl Setadcxx {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadcxx {
            pk: 0,
            u1: 0,
            u0: 0,
            x1_val: 0,
            x0_val: 0,
        };

        pub const fn pk(mut self, value: u32) -> Self {
            self.pk = value;
            self
        }

        pub const fn u1(mut self, value: u32) -> Self {
            self.u1 = value;
            self
        }

        pub const fn u0(mut self, value: u32) -> Self {
            self.u0 = value;
            self
        }

        pub const fn x1_val(mut self, value: u32) -> Self {
            self.x1_val = value;
            self
        }

        pub const fn x0_val(mut self, value: u32) -> Self {
            self.x0_val = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Setadcxx, EncodeError> {
            Ok(typed::Setadcxx {
                pk: fitted!(defs::SETADCXX, 0, self.pk),
                u1: fitted!(defs::SETADCXX, 1, self.u1),
                u0: fitted!(defs::SETADCXX, 2, self.u0),
                x1_val: fitted!(defs::SETADCXX, 3, self.x1_val),
                x0_val: fitted!(defs::SETADCXX, 4, self.x0_val),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `NOP`.
    pub const fn nop() -> Result<Instruction, EncodeError> {
        Ok(typed::nop())
    }

    /// `SEMINIT`.
    pub const fn seminit(
        new_max: u32,
        new_value: u32,
        semaphore_mask: u32,
    ) -> Result<Instruction, EncodeError> {
        let new_max = fitted!(defs::SEMINIT, 0, new_max);
        let new_value = fitted!(defs::SEMINIT, 1, new_value);
        let semaphore_mask = fitted!(defs::SEMINIT, 2, semaphore_mask);
        Ok(typed::seminit(new_max, new_value, semaphore_mask))
    }

    /// `SEMPOST`.
    pub const fn sempost(semaphore_mask: u32) -> Result<Instruction, EncodeError> {
        let semaphore_mask = fitted!(defs::SEMPOST, 0, semaphore_mask);
        Ok(typed::sempost(semaphore_mask))
    }

    /// `SEMGET`.
    pub const fn semget(semaphore_mask: u32) -> Result<Instruction, EncodeError> {
        let semaphore_mask = fitted!(defs::SEMGET, 0, semaphore_mask);
        Ok(typed::semget(semaphore_mask))
    }

    /// `SETDVALID`.
    pub const fn setdvalid(flip_src_b: u32, flip_src_a: u32) -> Result<Instruction, EncodeError> {
        let flip_src_b = fitted!(defs::SETDVALID, 0, flip_src_b);
        let flip_src_a = fitted!(defs::SETDVALID, 1, flip_src_a);
        Ok(typed::setdvalid(flip_src_b, flip_src_a))
    }

    /// `GATESRCRST`.
    pub const fn gatesrcrst(invalidate_src_b_cache: u32) -> Result<Instruction, EncodeError> {
        let invalidate_src_b_cache = fitted!(defs::GATESRCRST, 0, invalidate_src_b_cache);
        Ok(typed::gatesrcrst(invalidate_src_b_cache))
    }

    /// `MOVD2A_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Movd2A::ZERO.use_dst32b_lo(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movd2A {
        use_dst32b_lo: u32,
        src_row: u32,
        addr_mod: u32,
        move4_rows: u32,
        dst_row: u32,
    }

    impl Movd2A {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movd2A {
            use_dst32b_lo: 0,
            src_row: 0,
            addr_mod: 0,
            move4_rows: 0,
            dst_row: 0,
        };

        pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
            self.use_dst32b_lo = value;
            self
        }

        pub const fn src_row(mut self, value: u32) -> Self {
            self.src_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn move4_rows(mut self, value: u32) -> Self {
            self.move4_rows = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Movd2A, EncodeError> {
            Ok(typed::Movd2A {
                use_dst32b_lo: fitted!(defs::MOVD2A, 0, self.use_dst32b_lo),
                src_row: fitted!(defs::MOVD2A, 1, self.src_row),
                addr_mod: fitted!(defs::MOVD2A, 2, self.addr_mod),
                move4_rows: fitted!(defs::MOVD2A, 3, self.move4_rows),
                dst_row: fitted!(defs::MOVD2A, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `MOVD2B_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Movd2B::ZERO.use_dst32b_lo(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movd2B {
        use_dst32b_lo: u32,
        src_row: u32,
        addr_mod: u32,
        move4_rows: u32,
        dst_row: u32,
    }

    impl Movd2B {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movd2B {
            use_dst32b_lo: 0,
            src_row: 0,
            addr_mod: 0,
            move4_rows: 0,
            dst_row: 0,
        };

        pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
            self.use_dst32b_lo = value;
            self
        }

        pub const fn src_row(mut self, value: u32) -> Self {
            self.src_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn move4_rows(mut self, value: u32) -> Self {
            self.move4_rows = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Movd2B, EncodeError> {
            Ok(typed::Movd2B {
                use_dst32b_lo: fitted!(defs::MOVD2B, 0, self.use_dst32b_lo),
                src_row: fitted!(defs::MOVD2B, 1, self.src_row),
                addr_mod: fitted!(defs::MOVD2B, 2, self.addr_mod),
                move4_rows: fitted!(defs::MOVD2B, 3, self.move4_rows),
                dst_row: fitted!(defs::MOVD2B, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `MOVB2A_BH`.
    pub const fn movb2_a(
        src_a_row: u32,
        addr_mod: u32,
        move4_rows: u32,
        src_b_row: u32,
    ) -> Result<Instruction, EncodeError> {
        let src_a_row = fitted!(defs::MOVB2A, 0, src_a_row);
        let addr_mod = fitted!(defs::MOVB2A, 1, addr_mod);
        let move4_rows = fitted!(defs::MOVB2A, 2, move4_rows);
        let src_b_row = fitted!(defs::MOVB2A, 3, src_b_row);
        Ok(typed::movb2_a(src_a_row, addr_mod, move4_rows, src_b_row))
    }

    /// `MOVDBGA2D_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Movdbga2D::ZERO.use_dst32b_lo(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movdbga2D {
        use_dst32b_lo: u32,
        src_row: u32,
        addr_mod: u32,
        move8_rows: u32,
        dst_row: u32,
    }

    impl Movdbga2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movdbga2D {
            use_dst32b_lo: 0,
            src_row: 0,
            addr_mod: 0,
            move8_rows: 0,
            dst_row: 0,
        };

        pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
            self.use_dst32b_lo = value;
            self
        }

        pub const fn src_row(mut self, value: u32) -> Self {
            self.src_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn move8_rows(mut self, value: u32) -> Self {
            self.move8_rows = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Movdbga2D, EncodeError> {
            Ok(typed::Movdbga2D {
                use_dst32b_lo: fitted!(defs::MOVDBGA2D, 0, self.use_dst32b_lo),
                src_row: fitted!(defs::MOVDBGA2D, 1, self.src_row),
                addr_mod: fitted!(defs::MOVDBGA2D, 2, self.addr_mod),
                move8_rows: fitted!(defs::MOVDBGA2D, 3, self.move8_rows),
                dst_row: fitted!(defs::MOVDBGA2D, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ZEROSRC`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Zerosrc::ZERO.negative_inf_src_a(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Zerosrc {
        negative_inf_src_a: u32,
        single_bank_matrix_unit: u32,
        both_banks: u32,
        clear_src_b: u32,
        clear_src_a: u32,
    }

    impl Zerosrc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Zerosrc {
            negative_inf_src_a: 0,
            single_bank_matrix_unit: 0,
            both_banks: 0,
            clear_src_b: 0,
            clear_src_a: 0,
        };

        pub const fn negative_inf_src_a(mut self, value: u32) -> Self {
            self.negative_inf_src_a = value;
            self
        }

        pub const fn single_bank_matrix_unit(mut self, value: u32) -> Self {
            self.single_bank_matrix_unit = value;
            self
        }

        pub const fn both_banks(mut self, value: u32) -> Self {
            self.both_banks = value;
            self
        }

        pub const fn clear_src_b(mut self, value: u32) -> Self {
            self.clear_src_b = value;
            self
        }

        pub const fn clear_src_a(mut self, value: u32) -> Self {
            self.clear_src_a = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Zerosrc, EncodeError> {
            Ok(typed::Zerosrc {
                negative_inf_src_a: fitted!(defs::ZEROSRC, 0, self.negative_inf_src_a),
                single_bank_matrix_unit: fitted!(defs::ZEROSRC, 1, self.single_bank_matrix_unit),
                both_banks: fitted!(defs::ZEROSRC, 2, self.both_banks),
                clear_src_b: fitted!(defs::ZEROSRC, 3, self.clear_src_b),
                clear_src_a: fitted!(defs::ZEROSRC, 4, self.clear_src_a),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `MOVA2D_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Mova2D::ZERO.use_dst32b_lo(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Mova2D {
        use_dst32b_lo: u32,
        src_row: u32,
        addr_mod: u32,
        move8_rows: u32,
        dst_row: u32,
    }

    impl Mova2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Mova2D {
            use_dst32b_lo: 0,
            src_row: 0,
            addr_mod: 0,
            move8_rows: 0,
            dst_row: 0,
        };

        pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
            self.use_dst32b_lo = value;
            self
        }

        pub const fn src_row(mut self, value: u32) -> Self {
            self.src_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn move8_rows(mut self, value: u32) -> Self {
            self.move8_rows = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Mova2D, EncodeError> {
            Ok(typed::Mova2D {
                use_dst32b_lo: fitted!(defs::MOVA2D, 0, self.use_dst32b_lo),
                src_row: fitted!(defs::MOVA2D, 1, self.src_row),
                addr_mod: fitted!(defs::MOVA2D, 2, self.addr_mod),
                move8_rows: fitted!(defs::MOVA2D, 3, self.move8_rows),
                dst_row: fitted!(defs::MOVA2D, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `MOVB2D_BH`, built field by field.
    ///
    /// 7 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Movb2D::ZERO.use_dst32b_lo(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movb2D {
        use_dst32b_lo: u32,
        src_row: u32,
        addr_mod: u32,
        move4_rows: u32,
        broadcast1_row_to8: u32,
        broadcast_col0: u32,
        dst_row: u32,
    }

    impl Movb2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movb2D {
            use_dst32b_lo: 0,
            src_row: 0,
            addr_mod: 0,
            move4_rows: 0,
            broadcast1_row_to8: 0,
            broadcast_col0: 0,
            dst_row: 0,
        };

        pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
            self.use_dst32b_lo = value;
            self
        }

        pub const fn src_row(mut self, value: u32) -> Self {
            self.src_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn move4_rows(mut self, value: u32) -> Self {
            self.move4_rows = value;
            self
        }

        pub const fn broadcast1_row_to8(mut self, value: u32) -> Self {
            self.broadcast1_row_to8 = value;
            self
        }

        pub const fn broadcast_col0(mut self, value: u32) -> Self {
            self.broadcast_col0 = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Movb2D, EncodeError> {
            Ok(typed::Movb2D {
                use_dst32b_lo: fitted!(defs::MOVB2D, 0, self.use_dst32b_lo),
                src_row: fitted!(defs::MOVB2D, 1, self.src_row),
                addr_mod: fitted!(defs::MOVB2D, 2, self.addr_mod),
                move4_rows: fitted!(defs::MOVB2D, 3, self.move4_rows),
                broadcast1_row_to8: fitted!(defs::MOVB2D, 4, self.broadcast1_row_to8),
                broadcast_col0: fitted!(defs::MOVB2D, 5, self.broadcast_col0),
                dst_row: fitted!(defs::MOVB2D, 6, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ELWMUL_BH`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Elwmul::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwmul {
        flip_src_b: u32,
        flip_src_a: u32,
        broadcast_src_b_row: u32,
        broadcast_src_b_col0: u32,
        addr_mod: u32,
        dst_row: u32,
    }

    impl Elwmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwmul {
            flip_src_b: 0,
            flip_src_a: 0,
            broadcast_src_b_row: 0,
            broadcast_src_b_col0: 0,
            addr_mod: 0,
            dst_row: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
            self.broadcast_src_b_row = value;
            self
        }

        pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
            self.broadcast_src_b_col0 = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Elwmul, EncodeError> {
            Ok(typed::Elwmul {
                flip_src_b: fitted!(defs::ELWMUL, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::ELWMUL, 1, self.flip_src_a),
                broadcast_src_b_row: fitted!(defs::ELWMUL, 2, self.broadcast_src_b_row),
                broadcast_src_b_col0: fitted!(defs::ELWMUL, 3, self.broadcast_src_b_col0),
                addr_mod: fitted!(defs::ELWMUL, 4, self.addr_mod),
                dst_row: fitted!(defs::ELWMUL, 5, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ELWADD_BH`, built field by field.
    ///
    /// 7 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Elwadd::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwadd {
        flip_src_b: u32,
        flip_src_a: u32,
        add_dst: u32,
        broadcast_src_b_row: u32,
        broadcast_src_b_col0: u32,
        addr_mod: u32,
        dst_row: u32,
    }

    impl Elwadd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwadd {
            flip_src_b: 0,
            flip_src_a: 0,
            add_dst: 0,
            broadcast_src_b_row: 0,
            broadcast_src_b_col0: 0,
            addr_mod: 0,
            dst_row: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn add_dst(mut self, value: u32) -> Self {
            self.add_dst = value;
            self
        }

        pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
            self.broadcast_src_b_row = value;
            self
        }

        pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
            self.broadcast_src_b_col0 = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Elwadd, EncodeError> {
            Ok(typed::Elwadd {
                flip_src_b: fitted!(defs::ELWADD, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::ELWADD, 1, self.flip_src_a),
                add_dst: fitted!(defs::ELWADD, 2, self.add_dst),
                broadcast_src_b_row: fitted!(defs::ELWADD, 3, self.broadcast_src_b_row),
                broadcast_src_b_col0: fitted!(defs::ELWADD, 4, self.broadcast_src_b_col0),
                addr_mod: fitted!(defs::ELWADD, 5, self.addr_mod),
                dst_row: fitted!(defs::ELWADD, 6, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ELWSUB_BH`, built field by field.
    ///
    /// 7 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Elwsub::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwsub {
        flip_src_b: u32,
        flip_src_a: u32,
        add_dst: u32,
        broadcast_src_b_row: u32,
        broadcast_src_b_col0: u32,
        addr_mod: u32,
        dst_row: u32,
    }

    impl Elwsub {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwsub {
            flip_src_b: 0,
            flip_src_a: 0,
            add_dst: 0,
            broadcast_src_b_row: 0,
            broadcast_src_b_col0: 0,
            addr_mod: 0,
            dst_row: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn add_dst(mut self, value: u32) -> Self {
            self.add_dst = value;
            self
        }

        pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
            self.broadcast_src_b_row = value;
            self
        }

        pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
            self.broadcast_src_b_col0 = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Elwsub, EncodeError> {
            Ok(typed::Elwsub {
                flip_src_b: fitted!(defs::ELWSUB, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::ELWSUB, 1, self.flip_src_a),
                add_dst: fitted!(defs::ELWSUB, 2, self.add_dst),
                broadcast_src_b_row: fitted!(defs::ELWSUB, 3, self.broadcast_src_b_row),
                broadcast_src_b_col0: fitted!(defs::ELWSUB, 4, self.broadcast_src_b_col0),
                addr_mod: fitted!(defs::ELWSUB, 5, self.addr_mod),
                dst_row: fitted!(defs::ELWSUB, 6, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `GMPOOL_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Gmpool::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Gmpool {
        flip_src_b: u32,
        flip_src_a: u32,
        addr_mod: u32,
        arg_max: u32,
        dst_row: u32,
    }

    impl Gmpool {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Gmpool {
            flip_src_b: 0,
            flip_src_a: 0,
            addr_mod: 0,
            arg_max: 0,
            dst_row: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn arg_max(mut self, value: u32) -> Self {
            self.arg_max = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Gmpool, EncodeError> {
            Ok(typed::Gmpool {
                flip_src_b: fitted!(defs::GMPOOL, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::GMPOOL, 1, self.flip_src_a),
                addr_mod: fitted!(defs::GMPOOL, 2, self.addr_mod),
                arg_max: fitted!(defs::GMPOOL, 3, self.arg_max),
                dst_row: fitted!(defs::GMPOOL, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `ZEROACC_BH`.
    pub const fn zeroacc(
        mode: u32,
        use_dst32b: u32,
        addr_mod: u32,
        imm10: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::ZEROACC, 0, mode);
        let use_dst32b = fitted!(defs::ZEROACC, 1, use_dst32b);
        let addr_mod = fitted!(defs::ZEROACC, 3, addr_mod);
        let imm10 = fitted!(defs::ZEROACC, 4, imm10);
        Ok(typed::zeroacc(mode, use_dst32b, addr_mod, imm10))
    }

    /// `TRNSPSRCB`.
    pub const fn trnspsrcb() -> Result<Instruction, EncodeError> {
        Ok(typed::trnspsrcb())
    }

    /// `SHIFTXA`.
    pub const fn shiftxa(direction: u32) -> Result<Instruction, EncodeError> {
        let direction = fitted!(defs::SHIFTXA, 0, direction);
        Ok(typed::shiftxa(direction))
    }

    /// `SHIFTXB_BH`.
    pub const fn shiftxb(
        addr_mod: u32,
        shift_in_zero: u32,
        src_row: u32,
    ) -> Result<Instruction, EncodeError> {
        let addr_mod = fitted!(defs::SHIFTXB, 0, addr_mod);
        let shift_in_zero = fitted!(defs::SHIFTXB, 1, shift_in_zero);
        let src_row = fitted!(defs::SHIFTXB, 2, src_row);
        Ok(typed::shiftxb(addr_mod, shift_in_zero, src_row))
    }

    /// `CLREXPHIST`.
    pub const fn clrexphist() -> Result<Instruction, EncodeError> {
        Ok(typed::clrexphist())
    }

    /// `MVMUL_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Mvmul::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Mvmul {
        flip_src_b: u32,
        flip_src_a: u32,
        broadcast_src_b_row: u32,
        addr_mod: u32,
        dst_row: u32,
    }

    impl Mvmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Mvmul {
            flip_src_b: 0,
            flip_src_a: 0,
            broadcast_src_b_row: 0,
            addr_mod: 0,
            dst_row: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
            self.broadcast_src_b_row = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn dst_row(mut self, value: u32) -> Self {
            self.dst_row = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Mvmul, EncodeError> {
            Ok(typed::Mvmul {
                flip_src_b: fitted!(defs::MVMUL, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::MVMUL, 1, self.flip_src_a),
                broadcast_src_b_row: fitted!(defs::MVMUL, 2, self.broadcast_src_b_row),
                addr_mod: fitted!(defs::MVMUL, 3, self.addr_mod),
                dst_row: fitted!(defs::MVMUL, 4, self.dst_row),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `DOTPV_BH`.
    pub const fn dotpv(
        flip_src_b: u32,
        flip_src_a: u32,
        addr_mod: u32,
        dst_row: u32,
    ) -> Result<Instruction, EncodeError> {
        let flip_src_b = fitted!(defs::DOTPV, 0, flip_src_b);
        let flip_src_a = fitted!(defs::DOTPV, 1, flip_src_a);
        let addr_mod = fitted!(defs::DOTPV, 2, addr_mod);
        let dst_row = fitted!(defs::DOTPV, 3, dst_row);
        Ok(typed::dotpv(flip_src_b, flip_src_a, addr_mod, dst_row))
    }

    /// `GAPOOL_BH`.
    pub const fn gapool(
        flip_src_b: u32,
        flip_src_a: u32,
        addr_mod: u32,
        dst_row: u32,
    ) -> Result<Instruction, EncodeError> {
        let flip_src_b = fitted!(defs::GAPOOL, 0, flip_src_b);
        let flip_src_a = fitted!(defs::GAPOOL, 1, flip_src_a);
        let addr_mod = fitted!(defs::GAPOOL, 2, addr_mod);
        let dst_row = fitted!(defs::GAPOOL, 3, dst_row);
        Ok(typed::gapool(flip_src_b, flip_src_a, addr_mod, dst_row))
    }

    /// `CLEARDVALID`.
    pub const fn cleardvalid(
        flip_src_b: u32,
        flip_src_a: u32,
        keep_reading_same_src: u32,
        reset: u32,
    ) -> Result<Instruction, EncodeError> {
        let flip_src_b = fitted!(defs::CLEARDVALID, 0, flip_src_b);
        let flip_src_a = fitted!(defs::CLEARDVALID, 1, flip_src_a);
        let keep_reading_same_src = fitted!(defs::CLEARDVALID, 2, keep_reading_same_src);
        let reset = fitted!(defs::CLEARDVALID, 3, reset);
        Ok(typed::cleardvalid(
            flip_src_b,
            flip_src_a,
            keep_reading_same_src,
            reset,
        ))
    }

    /// `SETRWC`, built field by field.
    ///
    /// 13 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Setrwc::ZERO.flip_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setrwc {
        flip_src_b: u32,
        flip_src_a: u32,
        dst_cto_cr: u32,
        dst_cr: u32,
        src_b_cr: u32,
        src_a_cr: u32,
        dst_val: u32,
        src_b_val: u32,
        src_a_val: u32,
        fidelity: u32,
        dst: u32,
        src_b: u32,
        src_a: u32,
    }

    impl Setrwc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setrwc {
            flip_src_b: 0,
            flip_src_a: 0,
            dst_cto_cr: 0,
            dst_cr: 0,
            src_b_cr: 0,
            src_a_cr: 0,
            dst_val: 0,
            src_b_val: 0,
            src_a_val: 0,
            fidelity: 0,
            dst: 0,
            src_b: 0,
            src_a: 0,
        };

        pub const fn flip_src_b(mut self, value: u32) -> Self {
            self.flip_src_b = value;
            self
        }

        pub const fn flip_src_a(mut self, value: u32) -> Self {
            self.flip_src_a = value;
            self
        }

        pub const fn dst_cto_cr(mut self, value: u32) -> Self {
            self.dst_cto_cr = value;
            self
        }

        pub const fn dst_cr(mut self, value: u32) -> Self {
            self.dst_cr = value;
            self
        }

        pub const fn src_b_cr(mut self, value: u32) -> Self {
            self.src_b_cr = value;
            self
        }

        pub const fn src_a_cr(mut self, value: u32) -> Self {
            self.src_a_cr = value;
            self
        }

        pub const fn dst_val(mut self, value: u32) -> Self {
            self.dst_val = value;
            self
        }

        pub const fn src_b_val(mut self, value: u32) -> Self {
            self.src_b_val = value;
            self
        }

        pub const fn src_a_val(mut self, value: u32) -> Self {
            self.src_a_val = value;
            self
        }

        pub const fn fidelity(mut self, value: u32) -> Self {
            self.fidelity = value;
            self
        }

        pub const fn dst(mut self, value: u32) -> Self {
            self.dst = value;
            self
        }

        pub const fn src_b(mut self, value: u32) -> Self {
            self.src_b = value;
            self
        }

        pub const fn src_a(mut self, value: u32) -> Self {
            self.src_a = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Setrwc, EncodeError> {
            Ok(typed::Setrwc {
                flip_src_b: fitted!(defs::SETRWC, 0, self.flip_src_b),
                flip_src_a: fitted!(defs::SETRWC, 1, self.flip_src_a),
                dst_cto_cr: fitted!(defs::SETRWC, 2, self.dst_cto_cr),
                dst_cr: fitted!(defs::SETRWC, 3, self.dst_cr),
                src_b_cr: fitted!(defs::SETRWC, 4, self.src_b_cr),
                src_a_cr: fitted!(defs::SETRWC, 5, self.src_a_cr),
                dst_val: fitted!(defs::SETRWC, 6, self.dst_val),
                src_b_val: fitted!(defs::SETRWC, 7, self.src_b_val),
                src_a_val: fitted!(defs::SETRWC, 8, self.src_a_val),
                fidelity: fitted!(defs::SETRWC, 9, self.fidelity),
                dst: fitted!(defs::SETRWC, 10, self.dst),
                src_b: fitted!(defs::SETRWC, 11, self.src_b),
                src_a: fitted!(defs::SETRWC, 12, self.src_a),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `INCRWC`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Incrwc::ZERO.dst_cr(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incrwc {
        dst_cr: u32,
        src_b_cr: u32,
        src_a_cr: u32,
        dst_inc: u32,
        src_b_inc: u32,
        src_a_inc: u32,
    }

    impl Incrwc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incrwc {
            dst_cr: 0,
            src_b_cr: 0,
            src_a_cr: 0,
            dst_inc: 0,
            src_b_inc: 0,
            src_a_inc: 0,
        };

        pub const fn dst_cr(mut self, value: u32) -> Self {
            self.dst_cr = value;
            self
        }

        pub const fn src_b_cr(mut self, value: u32) -> Self {
            self.src_b_cr = value;
            self
        }

        pub const fn src_a_cr(mut self, value: u32) -> Self {
            self.src_a_cr = value;
            self
        }

        pub const fn dst_inc(mut self, value: u32) -> Self {
            self.dst_inc = value;
            self
        }

        pub const fn src_b_inc(mut self, value: u32) -> Self {
            self.src_b_inc = value;
            self
        }

        pub const fn src_a_inc(mut self, value: u32) -> Self {
            self.src_a_inc = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Incrwc, EncodeError> {
            Ok(typed::Incrwc {
                dst_cr: fitted!(defs::INCRWC, 0, self.dst_cr),
                src_b_cr: fitted!(defs::INCRWC, 1, self.src_b_cr),
                src_a_cr: fitted!(defs::INCRWC, 2, self.src_a_cr),
                dst_inc: fitted!(defs::INCRWC, 3, self.dst_inc),
                src_b_inc: fitted!(defs::INCRWC, 4, self.src_b_inc),
                src_a_inc: fitted!(defs::INCRWC, 5, self.src_a_inc),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `LOADIND`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Loadind::ZERO.size(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Loadind {
        size: u32,
        offset_half_reg: u32,
        offset_increment: u32,
        result_reg: u32,
        addr_reg: u32,
    }

    impl Loadind {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Loadind {
            size: 0,
            offset_half_reg: 0,
            offset_increment: 0,
            result_reg: 0,
            addr_reg: 0,
        };

        pub const fn size(mut self, value: u32) -> Self {
            self.size = value;
            self
        }

        pub const fn offset_half_reg(mut self, value: u32) -> Self {
            self.offset_half_reg = value;
            self
        }

        pub const fn offset_increment(mut self, value: u32) -> Self {
            self.offset_increment = value;
            self
        }

        pub const fn result_reg(mut self, value: u32) -> Self {
            self.result_reg = value;
            self
        }

        pub const fn addr_reg(mut self, value: u32) -> Self {
            self.addr_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Loadind, EncodeError> {
            Ok(typed::Loadind {
                size: fitted!(defs::LOADIND, 0, self.size),
                offset_half_reg: fitted!(defs::LOADIND, 1, self.offset_half_reg),
                offset_increment: fitted!(defs::LOADIND, 2, self.offset_increment),
                result_reg: fitted!(defs::LOADIND, 3, self.result_reg),
                addr_reg: fitted!(defs::LOADIND, 4, self.addr_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `STOREIND_L1`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `StoreindL1::ZERO.size(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct StoreindL1 {
        size: u32,
        offset_half_reg: u32,
        offset_increment: u32,
        data_reg: u32,
        addr_reg: u32,
    }

    impl StoreindL1 {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = StoreindL1 {
            size: 0,
            offset_half_reg: 0,
            offset_increment: 0,
            data_reg: 0,
            addr_reg: 0,
        };

        pub const fn size(mut self, value: u32) -> Self {
            self.size = value;
            self
        }

        pub const fn offset_half_reg(mut self, value: u32) -> Self {
            self.offset_half_reg = value;
            self
        }

        pub const fn offset_increment(mut self, value: u32) -> Self {
            self.offset_increment = value;
            self
        }

        pub const fn data_reg(mut self, value: u32) -> Self {
            self.data_reg = value;
            self
        }

        pub const fn addr_reg(mut self, value: u32) -> Self {
            self.addr_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::StoreindL1, EncodeError> {
            Ok(typed::StoreindL1 {
                size: fitted!(defs::STOREIND_L1, 0, self.size),
                offset_half_reg: fitted!(defs::STOREIND_L1, 1, self.offset_half_reg),
                offset_increment: fitted!(defs::STOREIND_L1, 2, self.offset_increment),
                data_reg: fitted!(defs::STOREIND_L1, 3, self.data_reg),
                addr_reg: fitted!(defs::STOREIND_L1, 4, self.addr_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `STOREIND_MMIO`.
    pub const fn storeind_mmio(
        offset_half_reg: u32,
        offset_increment: u32,
        data_reg: u32,
        addr_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let offset_half_reg = fitted!(defs::STOREIND_MMIO, 0, offset_half_reg);
        let offset_increment = fitted!(defs::STOREIND_MMIO, 1, offset_increment);
        let data_reg = fitted!(defs::STOREIND_MMIO, 2, data_reg);
        let addr_reg = fitted!(defs::STOREIND_MMIO, 3, addr_reg);
        Ok(typed::storeind_mmio(
            offset_half_reg,
            offset_increment,
            data_reg,
            addr_reg,
        ))
    }

    /// `STOREIND_Src`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `StoreindSrc::ZERO.store_to_src_b(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct StoreindSrc {
        store_to_src_b: u32,
        offset_half_reg: u32,
        offset_increment: u32,
        data_reg: u32,
        addr_reg: u32,
    }

    impl StoreindSrc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = StoreindSrc {
            store_to_src_b: 0,
            offset_half_reg: 0,
            offset_increment: 0,
            data_reg: 0,
            addr_reg: 0,
        };

        pub const fn store_to_src_b(mut self, value: u32) -> Self {
            self.store_to_src_b = value;
            self
        }

        pub const fn offset_half_reg(mut self, value: u32) -> Self {
            self.offset_half_reg = value;
            self
        }

        pub const fn offset_increment(mut self, value: u32) -> Self {
            self.offset_increment = value;
            self
        }

        pub const fn data_reg(mut self, value: u32) -> Self {
            self.data_reg = value;
            self
        }

        pub const fn addr_reg(mut self, value: u32) -> Self {
            self.addr_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::StoreindSrc, EncodeError> {
            Ok(typed::StoreindSrc {
                store_to_src_b: fitted!(defs::STOREIND_Src, 0, self.store_to_src_b),
                offset_half_reg: fitted!(defs::STOREIND_Src, 1, self.offset_half_reg),
                offset_increment: fitted!(defs::STOREIND_Src, 2, self.offset_increment),
                data_reg: fitted!(defs::STOREIND_Src, 3, self.data_reg),
                addr_reg: fitted!(defs::STOREIND_Src, 4, self.addr_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `LOADREG`.
    pub const fn loadreg(result_reg: u32, addr_lo: u32) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::LOADREG, 0, result_reg);
        let addr_lo = fitted!(defs::LOADREG, 1, addr_lo);
        Ok(typed::loadreg(result_reg, addr_lo))
    }

    /// `STOREREG`.
    pub const fn storereg(data_reg: u32, addr_lo: u32) -> Result<Instruction, EncodeError> {
        let data_reg = fitted!(defs::STOREREG, 0, data_reg);
        let addr_lo = fitted!(defs::STOREREG, 1, addr_lo);
        Ok(typed::storereg(data_reg, addr_lo))
    }

    /// `FLUSHDMA`.
    pub const fn flushdma(condition_mask: u32) -> Result<Instruction, EncodeError> {
        let condition_mask = fitted!(defs::FLUSHDMA, 0, condition_mask);
        Ok(typed::flushdma(condition_mask))
    }

    /// `DMANOP`.
    pub const fn dmanop() -> Result<Instruction, EncodeError> {
        Ok(typed::dmanop())
    }

    /// `ADDDMAREG`.
    pub const fn adddmareg(
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::ADDDMAREG, 0, result_reg);
        let right_reg = fitted!(defs::ADDDMAREG, 1, right_reg);
        let left_reg = fitted!(defs::ADDDMAREG, 2, left_reg);
        Ok(typed::adddmareg(result_reg, right_reg, left_reg))
    }

    /// `ADDDMAREGi`.
    pub const fn adddmare_gi(
        result_reg: u32,
        right_imm6: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::ADDDMAREGi, 0, result_reg);
        let right_imm6 = fitted!(defs::ADDDMAREGi, 1, right_imm6);
        let left_reg = fitted!(defs::ADDDMAREGi, 2, left_reg);
        Ok(typed::adddmare_gi(result_reg, right_imm6, left_reg))
    }

    /// `SUBDMAREG`.
    pub const fn subdmareg(
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::SUBDMAREG, 0, result_reg);
        let right_reg = fitted!(defs::SUBDMAREG, 1, right_reg);
        let left_reg = fitted!(defs::SUBDMAREG, 2, left_reg);
        Ok(typed::subdmareg(result_reg, right_reg, left_reg))
    }

    /// `SUBDMAREGi`.
    pub const fn subdmare_gi(
        result_reg: u32,
        right_imm6: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::SUBDMAREGi, 0, result_reg);
        let right_imm6 = fitted!(defs::SUBDMAREGi, 1, right_imm6);
        let left_reg = fitted!(defs::SUBDMAREGi, 2, left_reg);
        Ok(typed::subdmare_gi(result_reg, right_imm6, left_reg))
    }

    /// `MULDMAREG`.
    pub const fn muldmareg(
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::MULDMAREG, 0, result_reg);
        let right_reg = fitted!(defs::MULDMAREG, 1, right_reg);
        let left_reg = fitted!(defs::MULDMAREG, 2, left_reg);
        Ok(typed::muldmareg(result_reg, right_reg, left_reg))
    }

    /// `MULDMAREGi`.
    pub const fn muldmare_gi(
        result_reg: u32,
        right_imm6: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let result_reg = fitted!(defs::MULDMAREGi, 0, result_reg);
        let right_imm6 = fitted!(defs::MULDMAREGi, 1, right_imm6);
        let left_reg = fitted!(defs::MULDMAREGi, 2, left_reg);
        Ok(typed::muldmare_gi(result_reg, right_imm6, left_reg))
    }

    /// `BITWOPDMAREG`.
    pub const fn bitwopdmareg(
        mode: u32,
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::BITWOPDMAREG, 0, mode);
        let result_reg = fitted!(defs::BITWOPDMAREG, 1, result_reg);
        let right_reg = fitted!(defs::BITWOPDMAREG, 2, right_reg);
        let left_reg = fitted!(defs::BITWOPDMAREG, 3, left_reg);
        Ok(typed::bitwopdmareg(mode, result_reg, right_reg, left_reg))
    }

    /// `BITWOPDMAREGi`.
    pub const fn bitwopdmare_gi(
        mode: u32,
        result_reg: u32,
        right_imm6: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::BITWOPDMAREGi, 0, mode);
        let result_reg = fitted!(defs::BITWOPDMAREGi, 1, result_reg);
        let right_imm6 = fitted!(defs::BITWOPDMAREGi, 2, right_imm6);
        let left_reg = fitted!(defs::BITWOPDMAREGi, 3, left_reg);
        Ok(typed::bitwopdmare_gi(
            mode, result_reg, right_imm6, left_reg,
        ))
    }

    /// `SHIFTDMAREG`.
    pub const fn shiftdmareg(
        mode: u32,
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::SHIFTDMAREG, 0, mode);
        let result_reg = fitted!(defs::SHIFTDMAREG, 1, result_reg);
        let right_reg = fitted!(defs::SHIFTDMAREG, 2, right_reg);
        let left_reg = fitted!(defs::SHIFTDMAREG, 3, left_reg);
        Ok(typed::shiftdmareg(mode, result_reg, right_reg, left_reg))
    }

    /// `SHIFTDMAREGi`.
    pub const fn shiftdmare_gi(
        mode: u32,
        result_reg: u32,
        right_imm5: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::SHIFTDMAREGi, 0, mode);
        let result_reg = fitted!(defs::SHIFTDMAREGi, 1, result_reg);
        let right_imm5 = fitted!(defs::SHIFTDMAREGi, 2, right_imm5);
        let left_reg = fitted!(defs::SHIFTDMAREGi, 3, left_reg);
        Ok(typed::shiftdmare_gi(mode, result_reg, right_imm5, left_reg))
    }

    /// `CMPDMAREG`.
    pub const fn cmpdmareg(
        mode: u32,
        result_reg: u32,
        right_reg: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::CMPDMAREG, 0, mode);
        let result_reg = fitted!(defs::CMPDMAREG, 1, result_reg);
        let right_reg = fitted!(defs::CMPDMAREG, 2, right_reg);
        let left_reg = fitted!(defs::CMPDMAREG, 3, left_reg);
        Ok(typed::cmpdmareg(mode, result_reg, right_reg, left_reg))
    }

    /// `CMPDMAREGi`.
    pub const fn cmpdmare_gi(
        mode: u32,
        result_reg: u32,
        right_imm6: u32,
        left_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let mode = fitted!(defs::CMPDMAREGi, 0, mode);
        let result_reg = fitted!(defs::CMPDMAREGi, 1, result_reg);
        let right_imm6 = fitted!(defs::CMPDMAREGi, 2, right_imm6);
        let left_reg = fitted!(defs::CMPDMAREGi, 3, left_reg);
        Ok(typed::cmpdmare_gi(mode, result_reg, right_imm6, left_reg))
    }

    /// `ATGETM`.
    pub const fn atgetm(index: u32) -> Result<Instruction, EncodeError> {
        let index = fitted!(defs::ATGETM, 0, index);
        Ok(typed::atgetm(index))
    }

    /// `ATRELM`.
    pub const fn atrelm(index: u32) -> Result<Instruction, EncodeError> {
        let index = fitted!(defs::ATRELM, 0, index);
        Ok(typed::atrelm(index))
    }

    /// `ATINCGET`.
    pub const fn atincget(
        int_width: u32,
        ofs: u32,
        in_out_reg: u32,
        addr_reg: u32,
    ) -> Result<Instruction, EncodeError> {
        let int_width = fitted!(defs::ATINCGET, 0, int_width);
        let ofs = fitted!(defs::ATINCGET, 1, ofs);
        let in_out_reg = fitted!(defs::ATINCGET, 2, in_out_reg);
        let addr_reg = fitted!(defs::ATINCGET, 3, addr_reg);
        Ok(typed::atincget(int_width, ofs, in_out_reg, addr_reg))
    }

    /// `ATINCGETPTR`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Atincgetptr::ZERO.no_incr(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Atincgetptr {
        no_incr: u32,
        incr_log2: u32,
        int_width: u32,
        ofs: u32,
        result_reg: u32,
        addr_reg: u32,
    }

    impl Atincgetptr {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Atincgetptr {
            no_incr: 0,
            incr_log2: 0,
            int_width: 0,
            ofs: 0,
            result_reg: 0,
            addr_reg: 0,
        };

        pub const fn no_incr(mut self, value: u32) -> Self {
            self.no_incr = value;
            self
        }

        pub const fn incr_log2(mut self, value: u32) -> Self {
            self.incr_log2 = value;
            self
        }

        pub const fn int_width(mut self, value: u32) -> Self {
            self.int_width = value;
            self
        }

        pub const fn ofs(mut self, value: u32) -> Self {
            self.ofs = value;
            self
        }

        pub const fn result_reg(mut self, value: u32) -> Self {
            self.result_reg = value;
            self
        }

        pub const fn addr_reg(mut self, value: u32) -> Self {
            self.addr_reg = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Atincgetptr, EncodeError> {
            Ok(typed::Atincgetptr {
                no_incr: fitted!(defs::ATINCGETPTR, 0, self.no_incr),
                incr_log2: fitted!(defs::ATINCGETPTR, 1, self.incr_log2),
                int_width: fitted!(defs::ATINCGETPTR, 2, self.int_width),
                ofs: fitted!(defs::ATINCGETPTR, 3, self.ofs),
                result_reg: fitted!(defs::ATINCGETPTR, 4, self.result_reg),
                addr_reg: fitted!(defs::ATINCGETPTR, 5, self.addr_reg),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPLOAD_BH`.
    pub const fn sfpload(
        vd: u32,
        mod0: u32,
        addr_mod: u32,
        imm10: u32,
    ) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPLOAD, 0, vd);
        let mod0 = fitted!(defs::SFPLOAD, 1, mod0);
        let addr_mod = fitted!(defs::SFPLOAD, 2, addr_mod);
        let imm10 = fitted!(defs::SFPLOAD, 3, imm10);
        Ok(typed::sfpload(vd, mod0, addr_mod, imm10))
    }

    /// `SFPLOADMACRO_BH`, built field by field.
    ///
    /// 6 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfploadmacro::ZERO.macro_index(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfploadmacro {
        macro_index: u32,
        vd_lo: u32,
        mod0: u32,
        addr_mod: u32,
        imm9: u32,
        vd_hi: u32,
    }

    impl Sfploadmacro {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfploadmacro {
            macro_index: 0,
            vd_lo: 0,
            mod0: 0,
            addr_mod: 0,
            imm9: 0,
            vd_hi: 0,
        };

        pub const fn macro_index(mut self, value: u32) -> Self {
            self.macro_index = value;
            self
        }

        pub const fn vd_lo(mut self, value: u32) -> Self {
            self.vd_lo = value;
            self
        }

        pub const fn mod0(mut self, value: u32) -> Self {
            self.mod0 = value;
            self
        }

        pub const fn addr_mod(mut self, value: u32) -> Self {
            self.addr_mod = value;
            self
        }

        pub const fn imm9(mut self, value: u32) -> Self {
            self.imm9 = value;
            self
        }

        pub const fn vd_hi(mut self, value: u32) -> Self {
            self.vd_hi = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfploadmacro, EncodeError> {
            Ok(typed::Sfploadmacro {
                macro_index: fitted!(defs::SFPLOADMACRO, 0, self.macro_index),
                vd_lo: fitted!(defs::SFPLOADMACRO, 1, self.vd_lo),
                mod0: fitted!(defs::SFPLOADMACRO, 2, self.mod0),
                addr_mod: fitted!(defs::SFPLOADMACRO, 3, self.addr_mod),
                imm9: fitted!(defs::SFPLOADMACRO, 4, self.imm9),
                vd_hi: fitted!(defs::SFPLOADMACRO, 5, self.vd_hi),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPSTORE_BH`.
    pub const fn sfpstore(
        vd: u32,
        mod0: u32,
        addr_mod: u32,
        imm10: u32,
    ) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPSTORE, 0, vd);
        let mod0 = fitted!(defs::SFPSTORE, 1, mod0);
        let addr_mod = fitted!(defs::SFPSTORE, 2, addr_mod);
        let imm10 = fitted!(defs::SFPSTORE, 3, imm10);
        Ok(typed::sfpstore(vd, mod0, addr_mod, imm10))
    }

    /// `MOP`.
    pub const fn mop(template: u32, count1: u32, mask_lo: u32) -> Result<Instruction, EncodeError> {
        let template = fitted!(defs::MOP, 0, template);
        let count1 = fitted!(defs::MOP, 1, count1);
        let mask_lo = fitted!(defs::MOP, 2, mask_lo);
        Ok(typed::mop(template, count1, mask_lo))
    }

    /// `MOP_CFG`.
    pub const fn mop_cfg(mask_hi: u32) -> Result<Instruction, EncodeError> {
        let mask_hi = fitted!(defs::MOP_CFG, 0, mask_hi);
        Ok(typed::mop_cfg(mask_hi))
    }

    /// `SFPLOADI`.
    pub const fn sfploadi(vd: u32, mod0: u32, imm16: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPLOADI, 0, vd);
        let mod0 = fitted!(defs::SFPLOADI, 1, mod0);
        let imm16 = fitted!(defs::SFPLOADI, 2, imm16);
        Ok(typed::sfploadi(vd, mod0, imm16))
    }

    /// `SFPIADD`.
    pub const fn sfpiadd(
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm12 = fitted!(defs::SFPIADD, 0, imm12);
        let vc = fitted!(defs::SFPIADD, 1, vc);
        let vd = fitted!(defs::SFPIADD, 2, vd);
        let mod1 = fitted!(defs::SFPIADD, 3, mod1);
        Ok(typed::sfpiadd(imm12, vc, vd, mod1))
    }

    /// `SFPSWAP`.
    pub const fn sfpswap(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPSWAP, 0, vc);
        let vd = fitted!(defs::SFPSWAP, 1, vd);
        let mod1 = fitted!(defs::SFPSWAP, 2, mod1);
        Ok(typed::sfpswap(vc, vd, mod1))
    }

    /// `SFPCONFIG`.
    pub const fn sfpconfig(imm16: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let imm16 = fitted!(defs::SFPCONFIG, 0, imm16);
        let vd = fitted!(defs::SFPCONFIG, 1, vd);
        let mod1 = fitted!(defs::SFPCONFIG, 2, mod1);
        Ok(typed::sfpconfig(imm16, vd, mod1))
    }

    /// `SFPMAD`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfpmad::ZERO.va(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmad {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    }

    impl Sfpmad {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmad {
            va: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            mod1: 0,
        };

        pub const fn va(mut self, value: u32) -> Self {
            self.va = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfpmad, EncodeError> {
            Ok(typed::Sfpmad {
                va: fitted!(defs::SFPMAD, 0, self.va),
                vb: fitted!(defs::SFPMAD, 1, self.vb),
                vc: fitted!(defs::SFPMAD, 2, self.vc),
                vd: fitted!(defs::SFPMAD, 3, self.vd),
                mod1: fitted!(defs::SFPMAD, 4, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPADD`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfpadd::ZERO.va(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpadd {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    }

    impl Sfpadd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpadd {
            va: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            mod1: 0,
        };

        pub const fn va(mut self, value: u32) -> Self {
            self.va = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfpadd, EncodeError> {
            Ok(typed::Sfpadd {
                va: fitted!(defs::SFPADD, 0, self.va),
                vb: fitted!(defs::SFPADD, 1, self.vb),
                vc: fitted!(defs::SFPADD, 2, self.vc),
                vd: fitted!(defs::SFPADD, 3, self.vd),
                mod1: fitted!(defs::SFPADD, 4, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPMUL`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfpmul::ZERO.va(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmul {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    }

    impl Sfpmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmul {
            va: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            mod1: 0,
        };

        pub const fn va(mut self, value: u32) -> Self {
            self.va = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfpmul, EncodeError> {
            Ok(typed::Sfpmul {
                va: fitted!(defs::SFPMUL, 0, self.va),
                vb: fitted!(defs::SFPMUL, 1, self.vb),
                vc: fitted!(defs::SFPMUL, 2, self.vc),
                vd: fitted!(defs::SFPMUL, 3, self.vd),
                mod1: fitted!(defs::SFPMUL, 4, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPLUT`.
    pub const fn sfplut(vd: u32, mod0: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPLUT, 0, vd);
        let mod0 = fitted!(defs::SFPLUT, 1, mod0);
        Ok(typed::sfplut(vd, mod0))
    }

    /// `SFPMULI`.
    pub const fn sfpmuli(imm16: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let imm16 = fitted!(defs::SFPMULI, 0, imm16);
        let vd = fitted!(defs::SFPMULI, 1, vd);
        let mod1 = fitted!(defs::SFPMULI, 2, mod1);
        Ok(typed::sfpmuli(imm16, vd, mod1))
    }

    /// `SFPADDI`.
    pub const fn sfpaddi(imm16: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let imm16 = fitted!(defs::SFPADDI, 0, imm16);
        let vd = fitted!(defs::SFPADDI, 1, vd);
        let mod1 = fitted!(defs::SFPADDI, 2, mod1);
        Ok(typed::sfpaddi(imm16, vd, mod1))
    }

    /// `SFPDIVP2`.
    pub const fn sfpdivp2(
        imm8: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm8 = fitted!(defs::SFPDIVP2, 0, imm8);
        let vc = fitted!(defs::SFPDIVP2, 1, vc);
        let vd = fitted!(defs::SFPDIVP2, 2, vd);
        let mod1 = fitted!(defs::SFPDIVP2, 3, mod1);
        Ok(typed::sfpdivp2(imm8, vc, vd, mod1))
    }

    /// `SFPEXEXP`.
    pub const fn sfpexexp(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPEXEXP, 0, vc);
        let vd = fitted!(defs::SFPEXEXP, 1, vd);
        let mod1 = fitted!(defs::SFPEXEXP, 2, mod1);
        Ok(typed::sfpexexp(vc, vd, mod1))
    }

    /// `SFPEXMAN`.
    pub const fn sfpexman(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPEXMAN, 0, vc);
        let vd = fitted!(defs::SFPEXMAN, 1, vd);
        let mod1 = fitted!(defs::SFPEXMAN, 2, mod1);
        Ok(typed::sfpexman(vc, vd, mod1))
    }

    /// `SFPSHFT`.
    pub const fn sfpshft(
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm12 = fitted!(defs::SFPSHFT, 0, imm12);
        let vc = fitted!(defs::SFPSHFT, 1, vc);
        let vd = fitted!(defs::SFPSHFT, 2, vd);
        let mod1 = fitted!(defs::SFPSHFT, 3, mod1);
        Ok(typed::sfpshft(imm12, vc, vd, mod1))
    }

    /// `SFPSETCC`.
    pub const fn sfpsetcc(
        imm1: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm1 = fitted!(defs::SFPSETCC, 0, imm1);
        let vc = fitted!(defs::SFPSETCC, 1, vc);
        let vd = fitted!(defs::SFPSETCC, 2, vd);
        let mod1 = fitted!(defs::SFPSETCC, 3, mod1);
        Ok(typed::sfpsetcc(imm1, vc, vd, mod1))
    }

    /// `SFPMOV`.
    pub const fn sfpmov(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPMOV, 0, vc);
        let vd = fitted!(defs::SFPMOV, 1, vd);
        let mod1 = fitted!(defs::SFPMOV, 2, mod1);
        Ok(typed::sfpmov(vc, vd, mod1))
    }

    /// `SFPABS`.
    pub const fn sfpabs(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPABS, 0, vc);
        let vd = fitted!(defs::SFPABS, 1, vd);
        let mod1 = fitted!(defs::SFPABS, 2, mod1);
        Ok(typed::sfpabs(vc, vd, mod1))
    }

    /// `SFPAND_BH`.
    pub const fn sfpand(vb: u32, vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vb = fitted!(defs::SFPAND, 0, vb);
        let vc = fitted!(defs::SFPAND, 1, vc);
        let vd = fitted!(defs::SFPAND, 2, vd);
        let mod1 = fitted!(defs::SFPAND, 3, mod1);
        Ok(typed::sfpand(vb, vc, vd, mod1))
    }

    /// `SFPOR_BH`.
    pub const fn sfpor(vb: u32, vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vb = fitted!(defs::SFPOR, 0, vb);
        let vc = fitted!(defs::SFPOR, 1, vc);
        let vd = fitted!(defs::SFPOR, 2, vd);
        let mod1 = fitted!(defs::SFPOR, 3, mod1);
        Ok(typed::sfpor(vb, vc, vd, mod1))
    }

    /// `SFPNOT`.
    pub const fn sfpnot(vc: u32, vd: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPNOT, 0, vc);
        let vd = fitted!(defs::SFPNOT, 1, vd);
        Ok(typed::sfpnot(vc, vd))
    }

    /// `SFPLZ`.
    pub const fn sfplz(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPLZ, 0, vc);
        let vd = fitted!(defs::SFPLZ, 1, vd);
        let mod1 = fitted!(defs::SFPLZ, 2, mod1);
        Ok(typed::sfplz(vc, vd, mod1))
    }

    /// `SFPSETEXP`.
    pub const fn sfpsetexp(
        imm8: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm8 = fitted!(defs::SFPSETEXP, 0, imm8);
        let vc = fitted!(defs::SFPSETEXP, 1, vc);
        let vd = fitted!(defs::SFPSETEXP, 2, vd);
        let mod1 = fitted!(defs::SFPSETEXP, 3, mod1);
        Ok(typed::sfpsetexp(imm8, vc, vd, mod1))
    }

    /// `SFPSETMAN`.
    pub const fn sfpsetman(
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm12 = fitted!(defs::SFPSETMAN, 0, imm12);
        let vc = fitted!(defs::SFPSETMAN, 1, vc);
        let vd = fitted!(defs::SFPSETMAN, 2, vd);
        let mod1 = fitted!(defs::SFPSETMAN, 3, mod1);
        Ok(typed::sfpsetman(imm12, vc, vd, mod1))
    }

    /// `SFPPUSHC_BH`.
    pub const fn sfppushc(vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPPUSHC, 0, vd);
        let mod1 = fitted!(defs::SFPPUSHC, 1, mod1);
        Ok(typed::sfppushc(vd, mod1))
    }

    /// `SFPPOPC`.
    pub const fn sfppopc(vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPPOPC, 0, vd);
        let mod1 = fitted!(defs::SFPPOPC, 1, mod1);
        Ok(typed::sfppopc(vd, mod1))
    }

    /// `SFPSETSGN`.
    pub const fn sfpsetsgn(
        imm1: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let imm1 = fitted!(defs::SFPSETSGN, 0, imm1);
        let vc = fitted!(defs::SFPSETSGN, 1, vc);
        let vd = fitted!(defs::SFPSETSGN, 2, vd);
        let mod1 = fitted!(defs::SFPSETSGN, 3, mod1);
        Ok(typed::sfpsetsgn(imm1, vc, vd, mod1))
    }

    /// `SFPENCC`.
    pub const fn sfpencc(imm2: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let imm2 = fitted!(defs::SFPENCC, 0, imm2);
        let vd = fitted!(defs::SFPENCC, 1, vd);
        let mod1 = fitted!(defs::SFPENCC, 2, mod1);
        Ok(typed::sfpencc(imm2, vd, mod1))
    }

    /// `SFPCOMPC`.
    pub const fn sfpcompc(vd: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPCOMPC, 0, vd);
        Ok(typed::sfpcompc(vd))
    }

    /// `SFPTRANSP`.
    pub const fn sfptransp(vd: u32) -> Result<Instruction, EncodeError> {
        let vd = fitted!(defs::SFPTRANSP, 0, vd);
        Ok(typed::sfptransp(vd))
    }

    /// `SFPXOR`.
    pub const fn sfpxor(vc: u32, vd: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPXOR, 0, vc);
        let vd = fitted!(defs::SFPXOR, 1, vd);
        Ok(typed::sfpxor(vc, vd))
    }

    /// `SFPSTOCHRND_BH`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfpstochrnd::ZERO.rounding_mode(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpstochrnd {
        rounding_mode: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    }

    impl Sfpstochrnd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpstochrnd {
            rounding_mode: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            mod1: 0,
        };

        pub const fn rounding_mode(mut self, value: u32) -> Self {
            self.rounding_mode = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfpstochrnd, EncodeError> {
            Ok(typed::Sfpstochrnd {
                rounding_mode: fitted!(defs::SFPSTOCHRND, 0, self.rounding_mode),
                vb: fitted!(defs::SFPSTOCHRND, 1, self.vb),
                vc: fitted!(defs::SFPSTOCHRND, 2, self.vc),
                vd: fitted!(defs::SFPSTOCHRND, 3, self.vd),
                mod1: fitted!(defs::SFPSTOCHRND, 4, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPSTOCHRNDi_BH`, built field by field.
    ///
    /// 7 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `SfpstochrnDi::ZERO.rounding_mode(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct SfpstochrnDi {
        rounding_mode: u32,
        imm5: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        use_imm5: u32,
        mod1: u32,
    }

    impl SfpstochrnDi {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = SfpstochrnDi {
            rounding_mode: 0,
            imm5: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            use_imm5: 0,
            mod1: 0,
        };

        pub const fn rounding_mode(mut self, value: u32) -> Self {
            self.rounding_mode = value;
            self
        }

        pub const fn imm5(mut self, value: u32) -> Self {
            self.imm5 = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn use_imm5(mut self, value: u32) -> Self {
            self.use_imm5 = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::SfpstochrnDi, EncodeError> {
            Ok(typed::SfpstochrnDi {
                rounding_mode: fitted!(defs::SFPSTOCHRNDi, 0, self.rounding_mode),
                imm5: fitted!(defs::SFPSTOCHRNDi, 1, self.imm5),
                vb: fitted!(defs::SFPSTOCHRNDi, 2, self.vb),
                vc: fitted!(defs::SFPSTOCHRNDi, 3, self.vc),
                vd: fitted!(defs::SFPSTOCHRNDi, 4, self.vd),
                use_imm5: fitted!(defs::SFPSTOCHRNDi, 5, self.use_imm5),
                mod1: fitted!(defs::SFPSTOCHRNDi, 6, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPNOP`.
    pub const fn sfpnop() -> Result<Instruction, EncodeError> {
        Ok(typed::sfpnop())
    }

    /// `SFPCAST`.
    pub const fn sfpcast(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPCAST, 0, vc);
        let vd = fitted!(defs::SFPCAST, 1, vd);
        let mod1 = fitted!(defs::SFPCAST, 2, mod1);
        Ok(typed::sfpcast(vc, vd, mod1))
    }

    /// `SFPLE`.
    pub const fn sfple(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPLE, 0, vc);
        let vd = fitted!(defs::SFPLE, 1, vd);
        let mod1 = fitted!(defs::SFPLE, 2, mod1);
        Ok(typed::sfple(vc, vd, mod1))
    }

    /// `SFPGT`.
    pub const fn sfpgt(vc: u32, vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
        let vc = fitted!(defs::SFPGT, 0, vc);
        let vd = fitted!(defs::SFPGT, 1, vd);
        let mod1 = fitted!(defs::SFPGT, 2, mod1);
        Ok(typed::sfpgt(vc, vd, mod1))
    }

    /// `SFPMUL24`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `Sfpmul24::ZERO.va(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmul24 {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    }

    impl Sfpmul24 {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmul24 {
            va: 0,
            vb: 0,
            vc: 0,
            vd: 0,
            mod1: 0,
        };

        pub const fn va(mut self, value: u32) -> Self {
            self.va = value;
            self
        }

        pub const fn vb(mut self, value: u32) -> Self {
            self.vb = value;
            self
        }

        pub const fn vc(mut self, value: u32) -> Self {
            self.vc = value;
            self
        }

        pub const fn vd(mut self, value: u32) -> Self {
            self.vd = value;
            self
        }

        pub const fn mod1(mut self, value: u32) -> Self {
            self.mod1 = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::Sfpmul24, EncodeError> {
            Ok(typed::Sfpmul24 {
                va: fitted!(defs::SFPMUL24, 0, self.va),
                vb: fitted!(defs::SFPMUL24, 1, self.vb),
                vc: fitted!(defs::SFPMUL24, 2, self.vc),
                vd: fitted!(defs::SFPMUL24, 3, self.vd),
                mod1: fitted!(defs::SFPMUL24, 4, self.mod1),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `SFPARECIP`.
    pub const fn sfparecip(
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<Instruction, EncodeError> {
        let vb = fitted!(defs::SFPARECIP, 0, vb);
        let vc = fitted!(defs::SFPARECIP, 1, vc);
        let vd = fitted!(defs::SFPARECIP, 2, vd);
        let mod1 = fitted!(defs::SFPARECIP, 3, mod1);
        Ok(typed::sfparecip(vb, vc, vd, mod1))
    }

    /// `UNPACR_Regular`, built field by field.
    ///
    /// 12 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `UnpacrRegular::ZERO.which_unpacker(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct UnpacrRegular {
        which_unpacker: u32,
        ch1_y_inc: u32,
        ch1_z_inc: u32,
        ch0_y_inc: u32,
        ch0_z_inc: u32,
        context_number: u32,
        context_adc: u32,
        multi_context_mode: u32,
        flip_src: u32,
        all_datums_are_zero: u32,
        use_context_counter: u32,
        row_search: u32,
    }

    impl UnpacrRegular {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = UnpacrRegular {
            which_unpacker: 0,
            ch1_y_inc: 0,
            ch1_z_inc: 0,
            ch0_y_inc: 0,
            ch0_z_inc: 0,
            context_number: 0,
            context_adc: 0,
            multi_context_mode: 0,
            flip_src: 0,
            all_datums_are_zero: 0,
            use_context_counter: 0,
            row_search: 0,
        };

        pub const fn which_unpacker(mut self, value: u32) -> Self {
            self.which_unpacker = value;
            self
        }

        pub const fn ch1_y_inc(mut self, value: u32) -> Self {
            self.ch1_y_inc = value;
            self
        }

        pub const fn ch1_z_inc(mut self, value: u32) -> Self {
            self.ch1_z_inc = value;
            self
        }

        pub const fn ch0_y_inc(mut self, value: u32) -> Self {
            self.ch0_y_inc = value;
            self
        }

        pub const fn ch0_z_inc(mut self, value: u32) -> Self {
            self.ch0_z_inc = value;
            self
        }

        pub const fn context_number(mut self, value: u32) -> Self {
            self.context_number = value;
            self
        }

        pub const fn context_adc(mut self, value: u32) -> Self {
            self.context_adc = value;
            self
        }

        pub const fn multi_context_mode(mut self, value: u32) -> Self {
            self.multi_context_mode = value;
            self
        }

        pub const fn flip_src(mut self, value: u32) -> Self {
            self.flip_src = value;
            self
        }

        pub const fn all_datums_are_zero(mut self, value: u32) -> Self {
            self.all_datums_are_zero = value;
            self
        }

        pub const fn use_context_counter(mut self, value: u32) -> Self {
            self.use_context_counter = value;
            self
        }

        pub const fn row_search(mut self, value: u32) -> Self {
            self.row_search = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::UnpacrRegular, EncodeError> {
            Ok(typed::UnpacrRegular {
                which_unpacker: fitted!(defs::UNPACR_Regular, 0, self.which_unpacker),
                ch1_y_inc: fitted!(defs::UNPACR_Regular, 1, self.ch1_y_inc),
                ch1_z_inc: fitted!(defs::UNPACR_Regular, 2, self.ch1_z_inc),
                ch0_y_inc: fitted!(defs::UNPACR_Regular, 3, self.ch0_y_inc),
                ch0_z_inc: fitted!(defs::UNPACR_Regular, 4, self.ch0_z_inc),
                context_number: fitted!(defs::UNPACR_Regular, 5, self.context_number),
                context_adc: fitted!(defs::UNPACR_Regular, 6, self.context_adc),
                multi_context_mode: fitted!(defs::UNPACR_Regular, 7, self.multi_context_mode),
                flip_src: fitted!(defs::UNPACR_Regular, 8, self.flip_src),
                all_datums_are_zero: fitted!(defs::UNPACR_Regular, 9, self.all_datums_are_zero),
                use_context_counter: fitted!(defs::UNPACR_Regular, 10, self.use_context_counter),
                row_search: fitted!(defs::UNPACR_Regular, 11, self.row_search),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `UNPACR_IncrementContextCounter`.
    pub const fn unpacr_increment_context_counter(
        which_unpacker: u32,
    ) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_IncrementContextCounter, 0, which_unpacker);
        Ok(typed::unpacr_increment_context_counter(which_unpacker))
    }

    /// `UNPACR_FlushCache`.
    pub const fn unpacr_flush_cache(
        which_unpacker: u32,
        multi_context_mode: u32,
    ) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_FlushCache, 0, which_unpacker);
        let multi_context_mode = fitted!(defs::UNPACR_FlushCache, 1, multi_context_mode);
        Ok(typed::unpacr_flush_cache(
            which_unpacker,
            multi_context_mode,
        ))
    }

    /// `UNPACR_NOP_OverlayClear0`.
    pub const fn unpacr_nop_overlay_clear0(
        which_unpacker: u32,
    ) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_NOP_OverlayClear0, 0, which_unpacker);
        Ok(typed::unpacr_nop_overlay_clear0(which_unpacker))
    }

    /// `UNPACR_NOP_OverlayClear3`.
    pub const fn unpacr_nop_overlay_clear3(
        which_unpacker: u32,
        which_stream: u32,
        clear_count: u32,
    ) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_NOP_OverlayClear3, 0, which_unpacker);
        let which_stream = fitted!(defs::UNPACR_NOP_OverlayClear3, 1, which_stream);
        let clear_count = fitted!(defs::UNPACR_NOP_OverlayClear3, 2, clear_count);
        Ok(typed::unpacr_nop_overlay_clear3(
            which_unpacker,
            which_stream,
            clear_count,
        ))
    }

    /// `UNPACR_NOP_Nop`.
    pub const fn unpacr_nop_nop(which_unpacker: u32) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_NOP_Nop, 0, which_unpacker);
        Ok(typed::unpacr_nop_nop(which_unpacker))
    }

    /// `UNPACR_NOP_SETREG`, built field by field.
    ///
    /// 5 operands is too many to pass positionally without inviting a
    /// transposition, so each is named: `UnpacrNopSetreg::ZERO.which_unpacker(1).encode()`.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct UnpacrNopSetreg {
        which_unpacker: u32,
        addr_sel: u32,
        addr_mid: u32,
        value11: u32,
        accumulate: u32,
    }

    impl UnpacrNopSetreg {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = UnpacrNopSetreg {
            which_unpacker: 0,
            addr_sel: 0,
            addr_mid: 0,
            value11: 0,
            accumulate: 0,
        };

        pub const fn which_unpacker(mut self, value: u32) -> Self {
            self.which_unpacker = value;
            self
        }

        pub const fn addr_sel(mut self, value: u32) -> Self {
            self.addr_sel = value;
            self
        }

        pub const fn addr_mid(mut self, value: u32) -> Self {
            self.addr_mid = value;
            self
        }

        pub const fn value11(mut self, value: u32) -> Self {
            self.value11 = value;
            self
        }

        pub const fn accumulate(mut self, value: u32) -> Self {
            self.accumulate = value;
            self
        }

        /// The operands, each held to its field.
        pub const fn checked(self) -> Result<typed::UnpacrNopSetreg, EncodeError> {
            Ok(typed::UnpacrNopSetreg {
                which_unpacker: fitted!(defs::UNPACR_NOP_SETREG, 0, self.which_unpacker),
                addr_sel: fitted!(defs::UNPACR_NOP_SETREG, 1, self.addr_sel),
                addr_mid: fitted!(defs::UNPACR_NOP_SETREG, 2, self.addr_mid),
                value11: fitted!(defs::UNPACR_NOP_SETREG, 3, self.value11),
                accumulate: fitted!(defs::UNPACR_NOP_SETREG, 4, self.accumulate),
            })
        }

        pub const fn encode(self) -> Result<Instruction, EncodeError> {
            match self.checked() {
                Ok(operands) => Ok(operands.encode()),
                Err(e) => Err(e),
            }
        }
    }

    /// `UNPACR_NOP_SETDVALID_BH`.
    pub const fn unpacr_nop_setdvalid(which_unpacker: u32) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_NOP_SETDVALID, 0, which_unpacker);
        Ok(typed::unpacr_nop_setdvalid(which_unpacker))
    }

    /// `UNPACR_NOP_ZEROSRC_BH`.
    pub const fn unpacr_nop_zerosrc(
        which_unpacker: u32,
        wait_like_unpacr: u32,
        both_banks: u32,
        negative_inf_src_a: u32,
    ) -> Result<Instruction, EncodeError> {
        let which_unpacker = fitted!(defs::UNPACR_NOP_ZEROSRC, 0, which_unpacker);
        let wait_like_unpacr = fitted!(defs::UNPACR_NOP_ZEROSRC, 1, wait_like_unpacr);
        let both_banks = fitted!(defs::UNPACR_NOP_ZEROSRC, 2, both_banks);
        let negative_inf_src_a = fitted!(defs::UNPACR_NOP_ZEROSRC, 3, negative_inf_src_a);
        Ok(typed::unpacr_nop_zerosrc(
            which_unpacker,
            wait_like_unpacr,
            both_banks,
            negative_inf_src_a,
        ))
    }

    /// Encoders for the forms Blackhole replaces. Reaching one has to be
    /// deliberate.
    pub mod wormhole {
        use super::super::*;

        /// `STALLWAIT`.
        pub const fn stallwait(
            block_mask: u32,
            condition_mask: u32,
        ) -> Result<Instruction, EncodeError> {
            let block_mask = fitted!(defs::wormhole::STALLWAIT, 0, block_mask);
            let condition_mask = fitted!(defs::wormhole::STALLWAIT, 1, condition_mask);
            Ok(typed::wormhole::stallwait(block_mask, condition_mask))
        }

        /// `PACR`, built field by field.
        ///
        /// 7 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Pacr::ZERO.addr_mod(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Pacr {
            addr_mod: u32,
            zero_write: u32,
            packer_mask: u32,
            ovrd_thread_id: u32,
            concat: u32,
            flush: u32,
            last: u32,
        }

        impl Pacr {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Pacr {
                addr_mod: 0,
                zero_write: 0,
                packer_mask: 0,
                ovrd_thread_id: 0,
                concat: 0,
                flush: 0,
                last: 0,
            };

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn zero_write(mut self, value: u32) -> Self {
                self.zero_write = value;
                self
            }

            pub const fn packer_mask(mut self, value: u32) -> Self {
                self.packer_mask = value;
                self
            }

            pub const fn ovrd_thread_id(mut self, value: u32) -> Self {
                self.ovrd_thread_id = value;
                self
            }

            pub const fn concat(mut self, value: u32) -> Self {
                self.concat = value;
                self
            }

            pub const fn flush(mut self, value: u32) -> Self {
                self.flush = value;
                self
            }

            pub const fn last(mut self, value: u32) -> Self {
                self.last = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Pacr, EncodeError> {
                Ok(typed::wormhole::Pacr {
                    addr_mod: fitted!(defs::wormhole::PACR, 0, self.addr_mod),
                    zero_write: fitted!(defs::wormhole::PACR, 1, self.zero_write),
                    packer_mask: fitted!(defs::wormhole::PACR, 2, self.packer_mask),
                    ovrd_thread_id: fitted!(defs::wormhole::PACR, 3, self.ovrd_thread_id),
                    concat: fitted!(defs::wormhole::PACR, 4, self.concat),
                    flush: fitted!(defs::wormhole::PACR, 5, self.flush),
                    last: fitted!(defs::wormhole::PACR, 6, self.last),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `SFPLUTFP32`.
        pub const fn sfplutfp32(vd: u32, mod1: u32) -> Result<Instruction, EncodeError> {
            let vd = fitted!(defs::wormhole::SFPLUTFP32, 0, vd);
            let mod1 = fitted!(defs::wormhole::SFPLUTFP32, 1, mod1);
            Ok(typed::wormhole::sfplutfp32(vd, mod1))
        }

        /// `MOVD2A`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Movd2A::ZERO.use_dst32b_lo(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movd2A {
            use_dst32b_lo: u32,
            src_row: u32,
            addr_mod: u32,
            move4_rows: u32,
            dst_row: u32,
        }

        impl Movd2A {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movd2A {
                use_dst32b_lo: 0,
                src_row: 0,
                addr_mod: 0,
                move4_rows: 0,
                dst_row: 0,
            };

            pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
                self.use_dst32b_lo = value;
                self
            }

            pub const fn src_row(mut self, value: u32) -> Self {
                self.src_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn move4_rows(mut self, value: u32) -> Self {
                self.move4_rows = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Movd2A, EncodeError> {
                Ok(typed::wormhole::Movd2A {
                    use_dst32b_lo: fitted!(defs::wormhole::MOVD2A, 0, self.use_dst32b_lo),
                    src_row: fitted!(defs::wormhole::MOVD2A, 1, self.src_row),
                    addr_mod: fitted!(defs::wormhole::MOVD2A, 2, self.addr_mod),
                    move4_rows: fitted!(defs::wormhole::MOVD2A, 3, self.move4_rows),
                    dst_row: fitted!(defs::wormhole::MOVD2A, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `MOVD2B`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Movd2B::ZERO.use_dst32b_lo(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movd2B {
            use_dst32b_lo: u32,
            src_row: u32,
            addr_mod: u32,
            move4_rows: u32,
            dst_row: u32,
        }

        impl Movd2B {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movd2B {
                use_dst32b_lo: 0,
                src_row: 0,
                addr_mod: 0,
                move4_rows: 0,
                dst_row: 0,
            };

            pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
                self.use_dst32b_lo = value;
                self
            }

            pub const fn src_row(mut self, value: u32) -> Self {
                self.src_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn move4_rows(mut self, value: u32) -> Self {
                self.move4_rows = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Movd2B, EncodeError> {
                Ok(typed::wormhole::Movd2B {
                    use_dst32b_lo: fitted!(defs::wormhole::MOVD2B, 0, self.use_dst32b_lo),
                    src_row: fitted!(defs::wormhole::MOVD2B, 1, self.src_row),
                    addr_mod: fitted!(defs::wormhole::MOVD2B, 2, self.addr_mod),
                    move4_rows: fitted!(defs::wormhole::MOVD2B, 3, self.move4_rows),
                    dst_row: fitted!(defs::wormhole::MOVD2B, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `MOVB2A`.
        pub const fn movb2_a(
            src_a_row: u32,
            addr_mod: u32,
            move4_rows: u32,
            src_b_row: u32,
        ) -> Result<Instruction, EncodeError> {
            let src_a_row = fitted!(defs::wormhole::MOVB2A, 0, src_a_row);
            let addr_mod = fitted!(defs::wormhole::MOVB2A, 1, addr_mod);
            let move4_rows = fitted!(defs::wormhole::MOVB2A, 2, move4_rows);
            let src_b_row = fitted!(defs::wormhole::MOVB2A, 3, src_b_row);
            Ok(typed::wormhole::movb2_a(
                src_a_row, addr_mod, move4_rows, src_b_row,
            ))
        }

        /// `MOVDBGA2D`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Movdbga2D::ZERO.use_dst32b_lo(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movdbga2D {
            use_dst32b_lo: u32,
            src_row: u32,
            addr_mod: u32,
            move8_rows: u32,
            dst_row: u32,
        }

        impl Movdbga2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movdbga2D {
                use_dst32b_lo: 0,
                src_row: 0,
                addr_mod: 0,
                move8_rows: 0,
                dst_row: 0,
            };

            pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
                self.use_dst32b_lo = value;
                self
            }

            pub const fn src_row(mut self, value: u32) -> Self {
                self.src_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn move8_rows(mut self, value: u32) -> Self {
                self.move8_rows = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Movdbga2D, EncodeError> {
                Ok(typed::wormhole::Movdbga2D {
                    use_dst32b_lo: fitted!(defs::wormhole::MOVDBGA2D, 0, self.use_dst32b_lo),
                    src_row: fitted!(defs::wormhole::MOVDBGA2D, 1, self.src_row),
                    addr_mod: fitted!(defs::wormhole::MOVDBGA2D, 2, self.addr_mod),
                    move8_rows: fitted!(defs::wormhole::MOVDBGA2D, 3, self.move8_rows),
                    dst_row: fitted!(defs::wormhole::MOVDBGA2D, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `MOVA2D`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Mova2D::ZERO.use_dst32b_lo(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Mova2D {
            use_dst32b_lo: u32,
            src_row: u32,
            addr_mod: u32,
            move8_rows: u32,
            dst_row: u32,
        }

        impl Mova2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Mova2D {
                use_dst32b_lo: 0,
                src_row: 0,
                addr_mod: 0,
                move8_rows: 0,
                dst_row: 0,
            };

            pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
                self.use_dst32b_lo = value;
                self
            }

            pub const fn src_row(mut self, value: u32) -> Self {
                self.src_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn move8_rows(mut self, value: u32) -> Self {
                self.move8_rows = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Mova2D, EncodeError> {
                Ok(typed::wormhole::Mova2D {
                    use_dst32b_lo: fitted!(defs::wormhole::MOVA2D, 0, self.use_dst32b_lo),
                    src_row: fitted!(defs::wormhole::MOVA2D, 1, self.src_row),
                    addr_mod: fitted!(defs::wormhole::MOVA2D, 2, self.addr_mod),
                    move8_rows: fitted!(defs::wormhole::MOVA2D, 3, self.move8_rows),
                    dst_row: fitted!(defs::wormhole::MOVA2D, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `MOVB2D`, built field by field.
        ///
        /// 7 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Movb2D::ZERO.use_dst32b_lo(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movb2D {
            use_dst32b_lo: u32,
            src_row: u32,
            addr_mod: u32,
            move4_rows: u32,
            broadcast1_row_to8: u32,
            broadcast_col0: u32,
            dst_row: u32,
        }

        impl Movb2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movb2D {
                use_dst32b_lo: 0,
                src_row: 0,
                addr_mod: 0,
                move4_rows: 0,
                broadcast1_row_to8: 0,
                broadcast_col0: 0,
                dst_row: 0,
            };

            pub const fn use_dst32b_lo(mut self, value: u32) -> Self {
                self.use_dst32b_lo = value;
                self
            }

            pub const fn src_row(mut self, value: u32) -> Self {
                self.src_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn move4_rows(mut self, value: u32) -> Self {
                self.move4_rows = value;
                self
            }

            pub const fn broadcast1_row_to8(mut self, value: u32) -> Self {
                self.broadcast1_row_to8 = value;
                self
            }

            pub const fn broadcast_col0(mut self, value: u32) -> Self {
                self.broadcast_col0 = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Movb2D, EncodeError> {
                Ok(typed::wormhole::Movb2D {
                    use_dst32b_lo: fitted!(defs::wormhole::MOVB2D, 0, self.use_dst32b_lo),
                    src_row: fitted!(defs::wormhole::MOVB2D, 1, self.src_row),
                    addr_mod: fitted!(defs::wormhole::MOVB2D, 2, self.addr_mod),
                    move4_rows: fitted!(defs::wormhole::MOVB2D, 3, self.move4_rows),
                    broadcast1_row_to8: fitted!(defs::wormhole::MOVB2D, 4, self.broadcast1_row_to8),
                    broadcast_col0: fitted!(defs::wormhole::MOVB2D, 5, self.broadcast_col0),
                    dst_row: fitted!(defs::wormhole::MOVB2D, 6, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `ELWMUL`, built field by field.
        ///
        /// 6 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Elwmul::ZERO.flip_src_b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwmul {
            flip_src_b: u32,
            flip_src_a: u32,
            broadcast_src_b_row: u32,
            broadcast_src_b_col0: u32,
            addr_mod: u32,
            dst_row: u32,
        }

        impl Elwmul {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwmul {
                flip_src_b: 0,
                flip_src_a: 0,
                broadcast_src_b_row: 0,
                broadcast_src_b_col0: 0,
                addr_mod: 0,
                dst_row: 0,
            };

            pub const fn flip_src_b(mut self, value: u32) -> Self {
                self.flip_src_b = value;
                self
            }

            pub const fn flip_src_a(mut self, value: u32) -> Self {
                self.flip_src_a = value;
                self
            }

            pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
                self.broadcast_src_b_row = value;
                self
            }

            pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
                self.broadcast_src_b_col0 = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Elwmul, EncodeError> {
                Ok(typed::wormhole::Elwmul {
                    flip_src_b: fitted!(defs::wormhole::ELWMUL, 0, self.flip_src_b),
                    flip_src_a: fitted!(defs::wormhole::ELWMUL, 1, self.flip_src_a),
                    broadcast_src_b_row: fitted!(
                        defs::wormhole::ELWMUL,
                        2,
                        self.broadcast_src_b_row
                    ),
                    broadcast_src_b_col0: fitted!(
                        defs::wormhole::ELWMUL,
                        3,
                        self.broadcast_src_b_col0
                    ),
                    addr_mod: fitted!(defs::wormhole::ELWMUL, 4, self.addr_mod),
                    dst_row: fitted!(defs::wormhole::ELWMUL, 5, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `ELWADD`, built field by field.
        ///
        /// 7 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Elwadd::ZERO.flip_src_b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwadd {
            flip_src_b: u32,
            flip_src_a: u32,
            add_dst: u32,
            broadcast_src_b_row: u32,
            broadcast_src_b_col0: u32,
            addr_mod: u32,
            dst_row: u32,
        }

        impl Elwadd {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwadd {
                flip_src_b: 0,
                flip_src_a: 0,
                add_dst: 0,
                broadcast_src_b_row: 0,
                broadcast_src_b_col0: 0,
                addr_mod: 0,
                dst_row: 0,
            };

            pub const fn flip_src_b(mut self, value: u32) -> Self {
                self.flip_src_b = value;
                self
            }

            pub const fn flip_src_a(mut self, value: u32) -> Self {
                self.flip_src_a = value;
                self
            }

            pub const fn add_dst(mut self, value: u32) -> Self {
                self.add_dst = value;
                self
            }

            pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
                self.broadcast_src_b_row = value;
                self
            }

            pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
                self.broadcast_src_b_col0 = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Elwadd, EncodeError> {
                Ok(typed::wormhole::Elwadd {
                    flip_src_b: fitted!(defs::wormhole::ELWADD, 0, self.flip_src_b),
                    flip_src_a: fitted!(defs::wormhole::ELWADD, 1, self.flip_src_a),
                    add_dst: fitted!(defs::wormhole::ELWADD, 2, self.add_dst),
                    broadcast_src_b_row: fitted!(
                        defs::wormhole::ELWADD,
                        3,
                        self.broadcast_src_b_row
                    ),
                    broadcast_src_b_col0: fitted!(
                        defs::wormhole::ELWADD,
                        4,
                        self.broadcast_src_b_col0
                    ),
                    addr_mod: fitted!(defs::wormhole::ELWADD, 5, self.addr_mod),
                    dst_row: fitted!(defs::wormhole::ELWADD, 6, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `ELWSUB`, built field by field.
        ///
        /// 7 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Elwsub::ZERO.flip_src_b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwsub {
            flip_src_b: u32,
            flip_src_a: u32,
            add_dst: u32,
            broadcast_src_b_row: u32,
            broadcast_src_b_col0: u32,
            addr_mod: u32,
            dst_row: u32,
        }

        impl Elwsub {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwsub {
                flip_src_b: 0,
                flip_src_a: 0,
                add_dst: 0,
                broadcast_src_b_row: 0,
                broadcast_src_b_col0: 0,
                addr_mod: 0,
                dst_row: 0,
            };

            pub const fn flip_src_b(mut self, value: u32) -> Self {
                self.flip_src_b = value;
                self
            }

            pub const fn flip_src_a(mut self, value: u32) -> Self {
                self.flip_src_a = value;
                self
            }

            pub const fn add_dst(mut self, value: u32) -> Self {
                self.add_dst = value;
                self
            }

            pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
                self.broadcast_src_b_row = value;
                self
            }

            pub const fn broadcast_src_b_col0(mut self, value: u32) -> Self {
                self.broadcast_src_b_col0 = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Elwsub, EncodeError> {
                Ok(typed::wormhole::Elwsub {
                    flip_src_b: fitted!(defs::wormhole::ELWSUB, 0, self.flip_src_b),
                    flip_src_a: fitted!(defs::wormhole::ELWSUB, 1, self.flip_src_a),
                    add_dst: fitted!(defs::wormhole::ELWSUB, 2, self.add_dst),
                    broadcast_src_b_row: fitted!(
                        defs::wormhole::ELWSUB,
                        3,
                        self.broadcast_src_b_row
                    ),
                    broadcast_src_b_col0: fitted!(
                        defs::wormhole::ELWSUB,
                        4,
                        self.broadcast_src_b_col0
                    ),
                    addr_mod: fitted!(defs::wormhole::ELWSUB, 5, self.addr_mod),
                    dst_row: fitted!(defs::wormhole::ELWSUB, 6, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `GMPOOL`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Gmpool::ZERO.flip_src_b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Gmpool {
            flip_src_b: u32,
            flip_src_a: u32,
            addr_mod: u32,
            arg_max: u32,
            dst_row: u32,
        }

        impl Gmpool {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Gmpool {
                flip_src_b: 0,
                flip_src_a: 0,
                addr_mod: 0,
                arg_max: 0,
                dst_row: 0,
            };

            pub const fn flip_src_b(mut self, value: u32) -> Self {
                self.flip_src_b = value;
                self
            }

            pub const fn flip_src_a(mut self, value: u32) -> Self {
                self.flip_src_a = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn arg_max(mut self, value: u32) -> Self {
                self.arg_max = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Gmpool, EncodeError> {
                Ok(typed::wormhole::Gmpool {
                    flip_src_b: fitted!(defs::wormhole::GMPOOL, 0, self.flip_src_b),
                    flip_src_a: fitted!(defs::wormhole::GMPOOL, 1, self.flip_src_a),
                    addr_mod: fitted!(defs::wormhole::GMPOOL, 2, self.addr_mod),
                    arg_max: fitted!(defs::wormhole::GMPOOL, 3, self.arg_max),
                    dst_row: fitted!(defs::wormhole::GMPOOL, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `ZEROACC`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Zeroacc::ZERO.use_dst32b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Zeroacc {
            use_dst32b: u32,
            mode: u32,
            revert: u32,
            addr_mod: u32,
            imm10: u32,
        }

        impl Zeroacc {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Zeroacc {
                use_dst32b: 0,
                mode: 0,
                revert: 0,
                addr_mod: 0,
                imm10: 0,
            };

            pub const fn use_dst32b(mut self, value: u32) -> Self {
                self.use_dst32b = value;
                self
            }

            pub const fn mode(mut self, value: u32) -> Self {
                self.mode = value;
                self
            }

            pub const fn revert(mut self, value: u32) -> Self {
                self.revert = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn imm10(mut self, value: u32) -> Self {
                self.imm10 = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Zeroacc, EncodeError> {
                Ok(typed::wormhole::Zeroacc {
                    use_dst32b: fitted!(defs::wormhole::ZEROACC, 0, self.use_dst32b),
                    mode: fitted!(defs::wormhole::ZEROACC, 1, self.mode),
                    revert: fitted!(defs::wormhole::ZEROACC, 2, self.revert),
                    addr_mod: fitted!(defs::wormhole::ZEROACC, 3, self.addr_mod),
                    imm10: fitted!(defs::wormhole::ZEROACC, 4, self.imm10),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `SHIFTXB`.
        pub const fn shiftxb(
            addr_mod: u32,
            shift_in_zero: u32,
            src_row: u32,
        ) -> Result<Instruction, EncodeError> {
            let addr_mod = fitted!(defs::wormhole::SHIFTXB, 0, addr_mod);
            let shift_in_zero = fitted!(defs::wormhole::SHIFTXB, 1, shift_in_zero);
            let src_row = fitted!(defs::wormhole::SHIFTXB, 2, src_row);
            Ok(typed::wormhole::shiftxb(addr_mod, shift_in_zero, src_row))
        }

        /// `MVMUL`, built field by field.
        ///
        /// 5 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Mvmul::ZERO.flip_src_b(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Mvmul {
            flip_src_b: u32,
            flip_src_a: u32,
            broadcast_src_b_row: u32,
            addr_mod: u32,
            dst_row: u32,
        }

        impl Mvmul {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Mvmul {
                flip_src_b: 0,
                flip_src_a: 0,
                broadcast_src_b_row: 0,
                addr_mod: 0,
                dst_row: 0,
            };

            pub const fn flip_src_b(mut self, value: u32) -> Self {
                self.flip_src_b = value;
                self
            }

            pub const fn flip_src_a(mut self, value: u32) -> Self {
                self.flip_src_a = value;
                self
            }

            pub const fn broadcast_src_b_row(mut self, value: u32) -> Self {
                self.broadcast_src_b_row = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn dst_row(mut self, value: u32) -> Self {
                self.dst_row = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Mvmul, EncodeError> {
                Ok(typed::wormhole::Mvmul {
                    flip_src_b: fitted!(defs::wormhole::MVMUL, 0, self.flip_src_b),
                    flip_src_a: fitted!(defs::wormhole::MVMUL, 1, self.flip_src_a),
                    broadcast_src_b_row: fitted!(
                        defs::wormhole::MVMUL,
                        2,
                        self.broadcast_src_b_row
                    ),
                    addr_mod: fitted!(defs::wormhole::MVMUL, 3, self.addr_mod),
                    dst_row: fitted!(defs::wormhole::MVMUL, 4, self.dst_row),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `DOTPV`.
        pub const fn dotpv(
            flip_src_b: u32,
            flip_src_a: u32,
            addr_mod: u32,
            dst_row: u32,
        ) -> Result<Instruction, EncodeError> {
            let flip_src_b = fitted!(defs::wormhole::DOTPV, 0, flip_src_b);
            let flip_src_a = fitted!(defs::wormhole::DOTPV, 1, flip_src_a);
            let addr_mod = fitted!(defs::wormhole::DOTPV, 2, addr_mod);
            let dst_row = fitted!(defs::wormhole::DOTPV, 3, dst_row);
            Ok(typed::wormhole::dotpv(
                flip_src_b, flip_src_a, addr_mod, dst_row,
            ))
        }

        /// `GAPOOL`.
        pub const fn gapool(
            flip_src_b: u32,
            flip_src_a: u32,
            addr_mod: u32,
            dst_row: u32,
        ) -> Result<Instruction, EncodeError> {
            let flip_src_b = fitted!(defs::wormhole::GAPOOL, 0, flip_src_b);
            let flip_src_a = fitted!(defs::wormhole::GAPOOL, 1, flip_src_a);
            let addr_mod = fitted!(defs::wormhole::GAPOOL, 2, addr_mod);
            let dst_row = fitted!(defs::wormhole::GAPOOL, 3, dst_row);
            Ok(typed::wormhole::gapool(
                flip_src_b, flip_src_a, addr_mod, dst_row,
            ))
        }

        /// `SFPLOAD`.
        pub const fn sfpload(
            vd: u32,
            mod0: u32,
            addr_mod: u32,
            imm10: u32,
        ) -> Result<Instruction, EncodeError> {
            let vd = fitted!(defs::wormhole::SFPLOAD, 0, vd);
            let mod0 = fitted!(defs::wormhole::SFPLOAD, 1, mod0);
            let addr_mod = fitted!(defs::wormhole::SFPLOAD, 2, addr_mod);
            let imm10 = fitted!(defs::wormhole::SFPLOAD, 3, imm10);
            Ok(typed::wormhole::sfpload(vd, mod0, addr_mod, imm10))
        }

        /// `SFPLOADMACRO`, built field by field.
        ///
        /// 6 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `Sfploadmacro::ZERO.macro_index(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Sfploadmacro {
            macro_index: u32,
            vd_lo: u32,
            mod0: u32,
            addr_mod: u32,
            imm9: u32,
            vd_hi: u32,
        }

        impl Sfploadmacro {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Sfploadmacro {
                macro_index: 0,
                vd_lo: 0,
                mod0: 0,
                addr_mod: 0,
                imm9: 0,
                vd_hi: 0,
            };

            pub const fn macro_index(mut self, value: u32) -> Self {
                self.macro_index = value;
                self
            }

            pub const fn vd_lo(mut self, value: u32) -> Self {
                self.vd_lo = value;
                self
            }

            pub const fn mod0(mut self, value: u32) -> Self {
                self.mod0 = value;
                self
            }

            pub const fn addr_mod(mut self, value: u32) -> Self {
                self.addr_mod = value;
                self
            }

            pub const fn imm9(mut self, value: u32) -> Self {
                self.imm9 = value;
                self
            }

            pub const fn vd_hi(mut self, value: u32) -> Self {
                self.vd_hi = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::Sfploadmacro, EncodeError> {
                Ok(typed::wormhole::Sfploadmacro {
                    macro_index: fitted!(defs::wormhole::SFPLOADMACRO, 0, self.macro_index),
                    vd_lo: fitted!(defs::wormhole::SFPLOADMACRO, 1, self.vd_lo),
                    mod0: fitted!(defs::wormhole::SFPLOADMACRO, 2, self.mod0),
                    addr_mod: fitted!(defs::wormhole::SFPLOADMACRO, 3, self.addr_mod),
                    imm9: fitted!(defs::wormhole::SFPLOADMACRO, 4, self.imm9),
                    vd_hi: fitted!(defs::wormhole::SFPLOADMACRO, 5, self.vd_hi),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `SFPSTORE`.
        pub const fn sfpstore(
            vd: u32,
            mod0: u32,
            addr_mod: u32,
            imm10: u32,
        ) -> Result<Instruction, EncodeError> {
            let vd = fitted!(defs::wormhole::SFPSTORE, 0, vd);
            let mod0 = fitted!(defs::wormhole::SFPSTORE, 1, mod0);
            let addr_mod = fitted!(defs::wormhole::SFPSTORE, 2, addr_mod);
            let imm10 = fitted!(defs::wormhole::SFPSTORE, 3, imm10);
            Ok(typed::wormhole::sfpstore(vd, mod0, addr_mod, imm10))
        }

        /// `SFPAND`.
        pub const fn sfpand(vc: u32, vd: u32) -> Result<Instruction, EncodeError> {
            let vc = fitted!(defs::wormhole::SFPAND, 0, vc);
            let vd = fitted!(defs::wormhole::SFPAND, 1, vd);
            Ok(typed::wormhole::sfpand(vc, vd))
        }

        /// `SFPOR`.
        pub const fn sfpor(vc: u32, vd: u32) -> Result<Instruction, EncodeError> {
            let vc = fitted!(defs::wormhole::SFPOR, 0, vc);
            let vd = fitted!(defs::wormhole::SFPOR, 1, vd);
            Ok(typed::wormhole::sfpor(vc, vd))
        }

        /// `SFPPUSHC`.
        pub const fn sfppushc(vd: u32) -> Result<Instruction, EncodeError> {
            let vd = fitted!(defs::wormhole::SFPPUSHC, 0, vd);
            Ok(typed::wormhole::sfppushc(vd))
        }

        /// `SFPSTOCHRND`.
        pub const fn sfpstochrnd(
            rounding_mode: u32,
            vc: u32,
            vd: u32,
            mod1: u32,
        ) -> Result<Instruction, EncodeError> {
            let rounding_mode = fitted!(defs::wormhole::SFPSTOCHRND, 0, rounding_mode);
            let vc = fitted!(defs::wormhole::SFPSTOCHRND, 1, vc);
            let vd = fitted!(defs::wormhole::SFPSTOCHRND, 2, vd);
            let mod1 = fitted!(defs::wormhole::SFPSTOCHRND, 3, mod1);
            Ok(typed::wormhole::sfpstochrnd(rounding_mode, vc, vd, mod1))
        }

        /// `SFPSTOCHRNDi`, built field by field.
        ///
        /// 7 operands is too many to pass positionally without inviting a
        /// transposition, so each is named: `SfpstochrnDi::ZERO.rounding_mode(1).encode()`.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct SfpstochrnDi {
            rounding_mode: u32,
            imm5: u32,
            vb: u32,
            vc: u32,
            vd: u32,
            use_imm5: u32,
            mod1: u32,
        }

        impl SfpstochrnDi {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = SfpstochrnDi {
                rounding_mode: 0,
                imm5: 0,
                vb: 0,
                vc: 0,
                vd: 0,
                use_imm5: 0,
                mod1: 0,
            };

            pub const fn rounding_mode(mut self, value: u32) -> Self {
                self.rounding_mode = value;
                self
            }

            pub const fn imm5(mut self, value: u32) -> Self {
                self.imm5 = value;
                self
            }

            pub const fn vb(mut self, value: u32) -> Self {
                self.vb = value;
                self
            }

            pub const fn vc(mut self, value: u32) -> Self {
                self.vc = value;
                self
            }

            pub const fn vd(mut self, value: u32) -> Self {
                self.vd = value;
                self
            }

            pub const fn use_imm5(mut self, value: u32) -> Self {
                self.use_imm5 = value;
                self
            }

            pub const fn mod1(mut self, value: u32) -> Self {
                self.mod1 = value;
                self
            }

            /// The operands, each held to its field.
            pub const fn checked(self) -> Result<typed::wormhole::SfpstochrnDi, EncodeError> {
                Ok(typed::wormhole::SfpstochrnDi {
                    rounding_mode: fitted!(defs::wormhole::SFPSTOCHRNDi, 0, self.rounding_mode),
                    imm5: fitted!(defs::wormhole::SFPSTOCHRNDi, 1, self.imm5),
                    vb: fitted!(defs::wormhole::SFPSTOCHRNDi, 2, self.vb),
                    vc: fitted!(defs::wormhole::SFPSTOCHRNDi, 3, self.vc),
                    vd: fitted!(defs::wormhole::SFPSTOCHRNDi, 4, self.vd),
                    use_imm5: fitted!(defs::wormhole::SFPSTOCHRNDi, 5, self.use_imm5),
                    mod1: fitted!(defs::wormhole::SFPSTOCHRNDi, 6, self.mod1),
                })
            }

            pub const fn encode(self) -> Result<Instruction, EncodeError> {
                match self.checked() {
                    Ok(operands) => Ok(operands.encode()),
                    Err(e) => Err(e),
                }
            }
        }

        /// `UNPACR_NOP_ZEROSRC`.
        pub const fn unpacr_nop_zerosrc(
            which_unpacker: u32,
            wait_like_unpacr: u32,
            both_banks: u32,
            negative_inf_src_a: u32,
        ) -> Result<Instruction, EncodeError> {
            let which_unpacker = fitted!(defs::wormhole::UNPACR_NOP_ZEROSRC, 0, which_unpacker);
            let wait_like_unpacr = fitted!(defs::wormhole::UNPACR_NOP_ZEROSRC, 1, wait_like_unpacr);
            let both_banks = fitted!(defs::wormhole::UNPACR_NOP_ZEROSRC, 2, both_banks);
            let negative_inf_src_a =
                fitted!(defs::wormhole::UNPACR_NOP_ZEROSRC, 3, negative_inf_src_a);
            Ok(typed::wormhole::unpacr_nop_zerosrc(
                which_unpacker,
                wait_like_unpacr,
                both_banks,
                negative_inf_src_a,
            ))
        }

        /// `UNPACR_NOP_SETDVALID`.
        pub const fn unpacr_nop_setdvalid(which_unpacker: u32) -> Result<Instruction, EncodeError> {
            let which_unpacker = fitted!(defs::wormhole::UNPACR_NOP_SETDVALID, 0, which_unpacker);
            Ok(typed::wormhole::unpacr_nop_setdvalid(which_unpacker))
        }
    }
}

/// The encoders of [`encode`] for operands their types already hold to their
/// fields ([`Bits`]): there is nothing left to refuse, so each returns its instruction.
pub mod typed {
    use super::*;

    /// `ATCAS`.
    pub const fn atcas(
        set_val: Bits<4>,
        cmp_val: Bits<4>,
        ofs: Bits<2>,
        addr_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::ATCAS;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(set_val.get())
                | def.fields()[1].place(cmp_val.get())
                | def.fields()[2].place(ofs.get())
                | def.fields()[3].place(addr_reg.get()),
            def,
        )
    }

    /// `ATSWAP`.
    pub const fn atswap(
        single_data_reg: Bits<1>,
        mask: Bits<8>,
        data_reg: Bits<6>,
        addr_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::ATSWAP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(single_data_reg.get())
                | def.fields()[1].place(mask.get())
                | def.fields()[2].place(data_reg.get())
                | def.fields()[3].place(addr_reg.get()),
            def,
        )
    }

    /// `RMWCIB0`.
    pub const fn rmwcib0(mask: Bits<8>, new_value: Bits<8>, index4: Bits<8>) -> Instruction {
        let def = &defs::RMWCIB0;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mask.get())
                | def.fields()[1].place(new_value.get())
                | def.fields()[2].place(index4.get()),
            def,
        )
    }

    /// `RMWCIB1`.
    pub const fn rmwcib1(mask: Bits<8>, new_value: Bits<8>, index4: Bits<8>) -> Instruction {
        let def = &defs::RMWCIB1;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mask.get())
                | def.fields()[1].place(new_value.get())
                | def.fields()[2].place(index4.get()),
            def,
        )
    }

    /// `RMWCIB2`.
    pub const fn rmwcib2(mask: Bits<8>, new_value: Bits<8>, index4: Bits<8>) -> Instruction {
        let def = &defs::RMWCIB2;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mask.get())
                | def.fields()[1].place(new_value.get())
                | def.fields()[2].place(index4.get()),
            def,
        )
    }

    /// `RMWCIB3`.
    pub const fn rmwcib3(mask: Bits<8>, new_value: Bits<8>, index4: Bits<8>) -> Instruction {
        let def = &defs::RMWCIB3;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mask.get())
                | def.fields()[1].place(new_value.get())
                | def.fields()[2].place(index4.get()),
            def,
        )
    }

    /// `SETDMAREG_Immediate`.
    pub const fn setdmareg_immediate(new_value: Bits<16>, result_half_reg: Bits<7>) -> Instruction {
        let def = &defs::SETDMAREG_Immediate;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(new_value.get())
                | def.fields()[1].place(result_half_reg.get()),
            def,
        )
    }

    /// `SETDMAREG_Special`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct SetdmaregSpecial {
        pub result_size: Bits<2>,
        pub which_packers: Bits<4>,
        pub input_source: Bits<4>,
        pub input_half_reg: Bits<3>,
        pub result_half_reg: Bits<7>,
    }

    impl SetdmaregSpecial {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = SetdmaregSpecial {
            result_size: Bits::ZERO,
            which_packers: Bits::ZERO,
            input_source: Bits::ZERO,
            input_half_reg: Bits::ZERO,
            result_half_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETDMAREG_Special;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.result_size.get())
                    | def.fields()[1].place(self.which_packers.get())
                    | def.fields()[2].place(self.input_source.get())
                    | def.fields()[3].place(self.input_half_reg.get())
                    | def.fields()[4].place(self.result_half_reg.get()),
                def,
            )
        }
    }

    /// `STALLWAIT_BH`.
    pub const fn stallwait(block_mask: Bits<9>, condition_mask: Bits<13>) -> Instruction {
        let def = &defs::STALLWAIT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(block_mask.get())
                | def.fields()[1].place(condition_mask.get()),
            def,
        )
    }

    /// `SEMWAIT`.
    pub const fn semwait(
        block_mask: Bits<9>,
        semaphore_mask: Bits<8>,
        condition_mask: Bits<2>,
    ) -> Instruction {
        let def = &defs::SEMWAIT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(block_mask.get())
                | def.fields()[1].place(semaphore_mask.get())
                | def.fields()[2].place(condition_mask.get()),
            def,
        )
    }

    /// `STREAMWAIT`.
    pub const fn streamwait(
        block_mask: Bits<9>,
        target_value_lo: Bits<10>,
        condition_index: Bits<1>,
        stream_select: Bits<2>,
    ) -> Instruction {
        let def = &defs::STREAMWAIT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(block_mask.get())
                | def.fields()[1].place(target_value_lo.get())
                | def.fields()[2].place(condition_index.get())
                | def.fields()[3].place(stream_select.get()),
            def,
        )
    }

    /// `REPLAY`.
    pub const fn replay(
        index: Bits<5>,
        count: Bits<6>,
        exec: Bits<1>,
        load: Bits<1>,
    ) -> Instruction {
        let def = &defs::REPLAY;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(index.get())
                | def.fields()[1].place(count.get())
                | def.fields()[2].place(exec.get())
                | def.fields()[3].place(load.get()),
            def,
        )
    }

    /// `PACR_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Pacr {
        pub cfg_context: Bits<2>,
        pub row_pad_zero: Bits<3>,
        pub dst_access_mode: Bits<1>,
        pub addr_mod: Bits<2>,
        pub addr_cnt_context: Bits<2>,
        pub zero_write: Bits<1>,
        pub read_intf_sel: Bits<4>,
        pub ovrd_thread_id: Bits<1>,
        pub concat: Bits<1>,
        pub ctxt_ctrl: Bits<2>,
        pub flush: Bits<1>,
        pub last: Bits<1>,
    }

    impl Pacr {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Pacr {
            cfg_context: Bits::ZERO,
            row_pad_zero: Bits::ZERO,
            dst_access_mode: Bits::ZERO,
            addr_mod: Bits::ZERO,
            addr_cnt_context: Bits::ZERO,
            zero_write: Bits::ZERO,
            read_intf_sel: Bits::ZERO,
            ovrd_thread_id: Bits::ZERO,
            concat: Bits::ZERO,
            ctxt_ctrl: Bits::ZERO,
            flush: Bits::ZERO,
            last: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::PACR;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.cfg_context.get())
                    | def.fields()[1].place(self.row_pad_zero.get())
                    | def.fields()[2].place(self.dst_access_mode.get())
                    | def.fields()[3].place(self.addr_mod.get())
                    | def.fields()[4].place(self.addr_cnt_context.get())
                    | def.fields()[5].place(self.zero_write.get())
                    | def.fields()[6].place(self.read_intf_sel.get())
                    | def.fields()[7].place(self.ovrd_thread_id.get())
                    | def.fields()[8].place(self.concat.get())
                    | def.fields()[9].place(self.ctxt_ctrl.get())
                    | def.fields()[10].place(self.flush.get())
                    | def.fields()[11].place(self.last.get()),
                def,
            )
        }
    }

    /// `PACR_SETREG`.
    pub const fn pacr_setreg(
        addr_sel: Bits<1>,
        value10: Bits<10>,
        addr_mid: Bits<6>,
    ) -> Instruction {
        let def = &defs::PACR_SETREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(addr_sel.get())
                | def.fields()[1].place(value10.get())
                | def.fields()[2].place(addr_mid.get()),
            def,
        )
    }

    /// `SFPSHFT2`.
    pub const fn sfpshft2(vb: Bits<4>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSHFT2;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vb.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPSHFT2b`.
    pub const fn sfpshft2b(imm12: Bits<12>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSHFT2b;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm12.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPLUTFP32_BH`.
    pub const fn sfplutfp32(mod1_mirror: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPLUTFP32;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mod1_mirror.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `REG2FLOP_Configuration`.
    pub const fn reg2_flop_configuration(
        size_sel: Bits<2>,
        th_con_cfg_index: Bits<7>,
        input_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::REG2FLOP_Configuration;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(size_sel.get())
                | def.fields()[1].place(th_con_cfg_index.get())
                | def.fields()[2].place(input_reg.get()),
            def,
        )
    }

    /// `REG2FLOP_ADC`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Reg2FlopAdc {
        pub size_sel: Bits<2>,
        pub override_thread: Bits<1>,
        pub shift8: Bits<2>,
        pub thread_sel: Bits<2>,
        pub channel: Bits<1>,
        pub adc_sel: Bits<2>,
        pub cr: Bits<1>,
        pub xyzw: Bits<2>,
        pub input_reg: Bits<6>,
    }

    impl Reg2FlopAdc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Reg2FlopAdc {
            size_sel: Bits::ZERO,
            override_thread: Bits::ZERO,
            shift8: Bits::ZERO,
            thread_sel: Bits::ZERO,
            channel: Bits::ZERO,
            adc_sel: Bits::ZERO,
            cr: Bits::ZERO,
            xyzw: Bits::ZERO,
            input_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::REG2FLOP_ADC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.size_sel.get())
                    | def.fields()[1].place(self.override_thread.get())
                    | def.fields()[2].place(self.shift8.get())
                    | def.fields()[3].place(self.thread_sel.get())
                    | def.fields()[4].place(self.channel.get())
                    | def.fields()[5].place(self.adc_sel.get())
                    | def.fields()[6].place(self.cr.get())
                    | def.fields()[7].place(self.xyzw.get())
                    | def.fields()[8].place(self.input_reg.get()),
                def,
            )
        }
    }

    /// `XMOV`.
    pub const fn xmov() -> Instruction {
        let def = &defs::XMOV;
        Instruction::new(def.skeleton(), def)
    }

    /// `WRCFG`.
    pub const fn wrcfg(input_reg: Bits<6>, is128_bit: Bits<1>, cfg_index: Bits<11>) -> Instruction {
        let def = &defs::WRCFG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(input_reg.get())
                | def.fields()[1].place(is128_bit.get())
                | def.fields()[2].place(cfg_index.get()),
            def,
        )
    }

    /// `RDCFG`.
    pub const fn rdcfg(result_reg: Bits<6>, cfg_index: Bits<11>) -> Instruction {
        let def = &defs::RDCFG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(cfg_index.get()),
            def,
        )
    }

    /// `SETC16`.
    pub const fn setc16(cfg_index: Bits<8>, new_value: Bits<16>) -> Instruction {
        let def = &defs::SETC16;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(cfg_index.get())
                | def.fields()[1].place(new_value.get()),
            def,
        )
    }

    /// `STREAMWRCFG`.
    pub const fn streamwrcfg(
        stream_select: Bits<2>,
        reg_index: Bits<10>,
        cfg_index: Bits<11>,
    ) -> Instruction {
        let def = &defs::STREAMWRCFG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(stream_select.get())
                | def.fields()[1].place(reg_index.get())
                | def.fields()[2].place(cfg_index.get()),
            def,
        )
    }

    /// `CFGSHIFTMASK`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Cfgshiftmask {
        pub mask_mode: Bits<1>,
        pub alu_mode: Bits<3>,
        pub mask_width: Bits<5>,
        pub rotate_amt: Bits<5>,
        pub scratch_index: Bits<2>,
        pub cfg_index: Bits<8>,
    }

    impl Cfgshiftmask {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Cfgshiftmask {
            mask_mode: Bits::ZERO,
            alu_mode: Bits::ZERO,
            mask_width: Bits::ZERO,
            rotate_amt: Bits::ZERO,
            scratch_index: Bits::ZERO,
            cfg_index: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::CFGSHIFTMASK;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.mask_mode.get())
                    | def.fields()[1].place(self.alu_mode.get())
                    | def.fields()[2].place(self.mask_width.get())
                    | def.fields()[3].place(self.rotate_amt.get())
                    | def.fields()[4].place(self.scratch_index.get())
                    | def.fields()[5].place(self.cfg_index.get()),
                def,
            )
        }
    }

    /// `SETADC`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadc {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub channel: Bits<1>,
        pub xyzw: Bits<2>,
        pub new_value: Bits<18>,
    }

    impl Setadc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadc {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            channel: Bits::ZERO,
            xyzw: Bits::ZERO,
            new_value: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETADC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.channel.get())
                    | def.fields()[4].place(self.xyzw.get())
                    | def.fields()[5].place(self.new_value.get()),
                def,
            )
        }
    }

    /// `SETADCXY`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadcxy {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub y1_val: Bits<3>,
        pub x1_val: Bits<3>,
        pub y0_val: Bits<3>,
        pub x0_val: Bits<3>,
        pub y1: Bits<1>,
        pub x1: Bits<1>,
        pub y0: Bits<1>,
        pub x0: Bits<1>,
    }

    impl Setadcxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadcxy {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            y1_val: Bits::ZERO,
            x1_val: Bits::ZERO,
            y0_val: Bits::ZERO,
            x0_val: Bits::ZERO,
            y1: Bits::ZERO,
            x1: Bits::ZERO,
            y0: Bits::ZERO,
            x0: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETADCXY;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.y1_val.get())
                    | def.fields()[5].place(self.x1_val.get())
                    | def.fields()[6].place(self.y0_val.get())
                    | def.fields()[7].place(self.x0_val.get())
                    | def.fields()[8].place(self.y1.get())
                    | def.fields()[9].place(self.x1.get())
                    | def.fields()[10].place(self.y0.get())
                    | def.fields()[11].place(self.x0.get()),
                def,
            )
        }
    }

    /// `INCADCXY`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incadcxy {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub y1_inc: Bits<3>,
        pub x1_inc: Bits<3>,
        pub y0_inc: Bits<3>,
        pub x0_inc: Bits<3>,
    }

    impl Incadcxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incadcxy {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            y1_inc: Bits::ZERO,
            x1_inc: Bits::ZERO,
            y0_inc: Bits::ZERO,
            x0_inc: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::INCADCXY;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.y1_inc.get())
                    | def.fields()[5].place(self.x1_inc.get())
                    | def.fields()[6].place(self.y0_inc.get())
                    | def.fields()[7].place(self.x0_inc.get()),
                def,
            )
        }
    }

    /// `ADDRCRXY`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Addrcrxy {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub y1_inc: Bits<3>,
        pub x1_inc: Bits<3>,
        pub y0_inc: Bits<3>,
        pub x0_inc: Bits<3>,
        pub y1: Bits<1>,
        pub x1: Bits<1>,
        pub y0: Bits<1>,
        pub x0: Bits<1>,
    }

    impl Addrcrxy {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Addrcrxy {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            y1_inc: Bits::ZERO,
            x1_inc: Bits::ZERO,
            y0_inc: Bits::ZERO,
            x0_inc: Bits::ZERO,
            y1: Bits::ZERO,
            x1: Bits::ZERO,
            y0: Bits::ZERO,
            x0: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ADDRCRXY;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.y1_inc.get())
                    | def.fields()[5].place(self.x1_inc.get())
                    | def.fields()[6].place(self.y0_inc.get())
                    | def.fields()[7].place(self.x0_inc.get())
                    | def.fields()[8].place(self.y1.get())
                    | def.fields()[9].place(self.x1.get())
                    | def.fields()[10].place(self.y0.get())
                    | def.fields()[11].place(self.x0.get()),
                def,
            )
        }
    }

    /// `SETADCZW`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadczw {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub w1_val: Bits<3>,
        pub z1_val: Bits<3>,
        pub w0_val: Bits<3>,
        pub z0_val: Bits<3>,
        pub w1: Bits<1>,
        pub z1: Bits<1>,
        pub w0: Bits<1>,
        pub z0: Bits<1>,
    }

    impl Setadczw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadczw {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            w1_val: Bits::ZERO,
            z1_val: Bits::ZERO,
            w0_val: Bits::ZERO,
            z0_val: Bits::ZERO,
            w1: Bits::ZERO,
            z1: Bits::ZERO,
            w0: Bits::ZERO,
            z0: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETADCZW;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.w1_val.get())
                    | def.fields()[5].place(self.z1_val.get())
                    | def.fields()[6].place(self.w0_val.get())
                    | def.fields()[7].place(self.z0_val.get())
                    | def.fields()[8].place(self.w1.get())
                    | def.fields()[9].place(self.z1.get())
                    | def.fields()[10].place(self.w0.get())
                    | def.fields()[11].place(self.z0.get()),
                def,
            )
        }
    }

    /// `RESOURCEDECL`.
    pub const fn resourcedecl(
        linger_time: Bits<4>,
        resources: Bits<10>,
        op_class: Bits<5>,
    ) -> Instruction {
        let def = &defs::RESOURCEDECL;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(linger_time.get())
                | def.fields()[1].place(resources.get())
                | def.fields()[2].place(op_class.get()),
            def,
        )
    }

    /// `INCADCZW`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incadczw {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub w1_inc: Bits<3>,
        pub z1_inc: Bits<3>,
        pub w0_inc: Bits<3>,
        pub z0_inc: Bits<3>,
    }

    impl Incadczw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incadczw {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            w1_inc: Bits::ZERO,
            z1_inc: Bits::ZERO,
            w0_inc: Bits::ZERO,
            z0_inc: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::INCADCZW;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.w1_inc.get())
                    | def.fields()[5].place(self.z1_inc.get())
                    | def.fields()[6].place(self.w0_inc.get())
                    | def.fields()[7].place(self.z0_inc.get()),
                def,
            )
        }
    }

    /// `ADDRCRZW`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Addrcrzw {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub thread_override: Bits<2>,
        pub w1_inc: Bits<3>,
        pub z1_inc: Bits<3>,
        pub w0_inc: Bits<3>,
        pub z0_inc: Bits<3>,
        pub w1: Bits<1>,
        pub z1: Bits<1>,
        pub w0: Bits<1>,
        pub z0: Bits<1>,
    }

    impl Addrcrzw {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Addrcrzw {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            thread_override: Bits::ZERO,
            w1_inc: Bits::ZERO,
            z1_inc: Bits::ZERO,
            w0_inc: Bits::ZERO,
            z0_inc: Bits::ZERO,
            w1: Bits::ZERO,
            z1: Bits::ZERO,
            w0: Bits::ZERO,
            z0: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ADDRCRZW;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.thread_override.get())
                    | def.fields()[4].place(self.w1_inc.get())
                    | def.fields()[5].place(self.z1_inc.get())
                    | def.fields()[6].place(self.w0_inc.get())
                    | def.fields()[7].place(self.z0_inc.get())
                    | def.fields()[8].place(self.w1.get())
                    | def.fields()[9].place(self.z1.get())
                    | def.fields()[10].place(self.w0.get())
                    | def.fields()[11].place(self.z0.get()),
                def,
            )
        }
    }

    /// `SETADCXX`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setadcxx {
        pub pk: Bits<1>,
        pub u1: Bits<1>,
        pub u0: Bits<1>,
        pub x1_val: Bits<10>,
        pub x0_val: Bits<10>,
    }

    impl Setadcxx {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setadcxx {
            pk: Bits::ZERO,
            u1: Bits::ZERO,
            u0: Bits::ZERO,
            x1_val: Bits::ZERO,
            x0_val: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETADCXX;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.pk.get())
                    | def.fields()[1].place(self.u1.get())
                    | def.fields()[2].place(self.u0.get())
                    | def.fields()[3].place(self.x1_val.get())
                    | def.fields()[4].place(self.x0_val.get()),
                def,
            )
        }
    }

    /// `NOP`.
    pub const fn nop() -> Instruction {
        let def = &defs::NOP;
        Instruction::new(def.skeleton(), def)
    }

    /// `SEMINIT`.
    pub const fn seminit(
        new_max: Bits<4>,
        new_value: Bits<4>,
        semaphore_mask: Bits<8>,
    ) -> Instruction {
        let def = &defs::SEMINIT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(new_max.get())
                | def.fields()[1].place(new_value.get())
                | def.fields()[2].place(semaphore_mask.get()),
            def,
        )
    }

    /// `SEMPOST`.
    pub const fn sempost(semaphore_mask: Bits<8>) -> Instruction {
        let def = &defs::SEMPOST;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(semaphore_mask.get()),
            def,
        )
    }

    /// `SEMGET`.
    pub const fn semget(semaphore_mask: Bits<8>) -> Instruction {
        let def = &defs::SEMGET;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(semaphore_mask.get()),
            def,
        )
    }

    /// `SETDVALID`.
    pub const fn setdvalid(flip_src_b: Bits<1>, flip_src_a: Bits<1>) -> Instruction {
        let def = &defs::SETDVALID;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(flip_src_b.get())
                | def.fields()[1].place(flip_src_a.get()),
            def,
        )
    }

    /// `GATESRCRST`.
    pub const fn gatesrcrst(invalidate_src_b_cache: Bits<1>) -> Instruction {
        let def = &defs::GATESRCRST;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(invalidate_src_b_cache.get()),
            def,
        )
    }

    /// `MOVD2A_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movd2A {
        pub use_dst32b_lo: Bits<1>,
        pub src_row: Bits<6>,
        pub addr_mod: Bits<3>,
        pub move4_rows: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Movd2A {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movd2A {
            use_dst32b_lo: Bits::ZERO,
            src_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            move4_rows: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MOVD2A;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.use_dst32b_lo.get())
                    | def.fields()[1].place(self.src_row.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.move4_rows.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `MOVD2B_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movd2B {
        pub use_dst32b_lo: Bits<1>,
        pub src_row: Bits<6>,
        pub addr_mod: Bits<3>,
        pub move4_rows: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Movd2B {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movd2B {
            use_dst32b_lo: Bits::ZERO,
            src_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            move4_rows: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MOVD2B;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.use_dst32b_lo.get())
                    | def.fields()[1].place(self.src_row.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.move4_rows.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `MOVB2A_BH`.
    pub const fn movb2_a(
        src_a_row: Bits<6>,
        addr_mod: Bits<3>,
        move4_rows: Bits<1>,
        src_b_row: Bits<6>,
    ) -> Instruction {
        let def = &defs::MOVB2A;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(src_a_row.get())
                | def.fields()[1].place(addr_mod.get())
                | def.fields()[2].place(move4_rows.get())
                | def.fields()[3].place(src_b_row.get()),
            def,
        )
    }

    /// `MOVDBGA2D_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movdbga2D {
        pub use_dst32b_lo: Bits<1>,
        pub src_row: Bits<6>,
        pub addr_mod: Bits<3>,
        pub move8_rows: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Movdbga2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movdbga2D {
            use_dst32b_lo: Bits::ZERO,
            src_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            move8_rows: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MOVDBGA2D;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.use_dst32b_lo.get())
                    | def.fields()[1].place(self.src_row.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.move8_rows.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `ZEROSRC`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Zerosrc {
        pub negative_inf_src_a: Bits<1>,
        pub single_bank_matrix_unit: Bits<1>,
        pub both_banks: Bits<1>,
        pub clear_src_b: Bits<1>,
        pub clear_src_a: Bits<1>,
    }

    impl Zerosrc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Zerosrc {
            negative_inf_src_a: Bits::ZERO,
            single_bank_matrix_unit: Bits::ZERO,
            both_banks: Bits::ZERO,
            clear_src_b: Bits::ZERO,
            clear_src_a: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ZEROSRC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.negative_inf_src_a.get())
                    | def.fields()[1].place(self.single_bank_matrix_unit.get())
                    | def.fields()[2].place(self.both_banks.get())
                    | def.fields()[3].place(self.clear_src_b.get())
                    | def.fields()[4].place(self.clear_src_a.get()),
                def,
            )
        }
    }

    /// `MOVA2D_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Mova2D {
        pub use_dst32b_lo: Bits<1>,
        pub src_row: Bits<6>,
        pub addr_mod: Bits<3>,
        pub move8_rows: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Mova2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Mova2D {
            use_dst32b_lo: Bits::ZERO,
            src_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            move8_rows: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MOVA2D;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.use_dst32b_lo.get())
                    | def.fields()[1].place(self.src_row.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.move8_rows.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `MOVB2D_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Movb2D {
        pub use_dst32b_lo: Bits<1>,
        pub src_row: Bits<6>,
        pub addr_mod: Bits<3>,
        pub move4_rows: Bits<1>,
        pub broadcast1_row_to8: Bits<1>,
        pub broadcast_col0: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Movb2D {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Movb2D {
            use_dst32b_lo: Bits::ZERO,
            src_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            move4_rows: Bits::ZERO,
            broadcast1_row_to8: Bits::ZERO,
            broadcast_col0: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MOVB2D;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.use_dst32b_lo.get())
                    | def.fields()[1].place(self.src_row.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.move4_rows.get())
                    | def.fields()[4].place(self.broadcast1_row_to8.get())
                    | def.fields()[5].place(self.broadcast_col0.get())
                    | def.fields()[6].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `ELWMUL_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwmul {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub broadcast_src_b_row: Bits<1>,
        pub broadcast_src_b_col0: Bits<1>,
        pub addr_mod: Bits<3>,
        pub dst_row: Bits<10>,
    }

    impl Elwmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwmul {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            broadcast_src_b_row: Bits::ZERO,
            broadcast_src_b_col0: Bits::ZERO,
            addr_mod: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ELWMUL;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.broadcast_src_b_row.get())
                    | def.fields()[3].place(self.broadcast_src_b_col0.get())
                    | def.fields()[4].place(self.addr_mod.get())
                    | def.fields()[5].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `ELWADD_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwadd {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub add_dst: Bits<1>,
        pub broadcast_src_b_row: Bits<1>,
        pub broadcast_src_b_col0: Bits<1>,
        pub addr_mod: Bits<3>,
        pub dst_row: Bits<10>,
    }

    impl Elwadd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwadd {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            add_dst: Bits::ZERO,
            broadcast_src_b_row: Bits::ZERO,
            broadcast_src_b_col0: Bits::ZERO,
            addr_mod: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ELWADD;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.add_dst.get())
                    | def.fields()[3].place(self.broadcast_src_b_row.get())
                    | def.fields()[4].place(self.broadcast_src_b_col0.get())
                    | def.fields()[5].place(self.addr_mod.get())
                    | def.fields()[6].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `ELWSUB_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Elwsub {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub add_dst: Bits<1>,
        pub broadcast_src_b_row: Bits<1>,
        pub broadcast_src_b_col0: Bits<1>,
        pub addr_mod: Bits<3>,
        pub dst_row: Bits<10>,
    }

    impl Elwsub {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Elwsub {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            add_dst: Bits::ZERO,
            broadcast_src_b_row: Bits::ZERO,
            broadcast_src_b_col0: Bits::ZERO,
            addr_mod: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ELWSUB;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.add_dst.get())
                    | def.fields()[3].place(self.broadcast_src_b_row.get())
                    | def.fields()[4].place(self.broadcast_src_b_col0.get())
                    | def.fields()[5].place(self.addr_mod.get())
                    | def.fields()[6].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `GMPOOL_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Gmpool {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub addr_mod: Bits<3>,
        pub arg_max: Bits<1>,
        pub dst_row: Bits<10>,
    }

    impl Gmpool {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Gmpool {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            addr_mod: Bits::ZERO,
            arg_max: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::GMPOOL;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.addr_mod.get())
                    | def.fields()[3].place(self.arg_max.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `ZEROACC_BH`.
    pub const fn zeroacc(
        mode: Bits<3>,
        use_dst32b: Bits<1>,
        addr_mod: Bits<3>,
        imm10: Bits<10>,
    ) -> Instruction {
        let def = &defs::ZEROACC;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(use_dst32b.get())
                | def.fields()[3].place(addr_mod.get())
                | def.fields()[4].place(imm10.get()),
            def,
        )
    }

    /// `TRNSPSRCB`.
    pub const fn trnspsrcb() -> Instruction {
        let def = &defs::TRNSPSRCB;
        Instruction::new(def.skeleton(), def)
    }

    /// `SHIFTXA`.
    pub const fn shiftxa(direction: Bits<2>) -> Instruction {
        let def = &defs::SHIFTXA;
        Instruction::new(def.skeleton() | def.fields()[0].place(direction.get()), def)
    }

    /// `SHIFTXB_BH`.
    pub const fn shiftxb(
        addr_mod: Bits<3>,
        shift_in_zero: Bits<1>,
        src_row: Bits<6>,
    ) -> Instruction {
        let def = &defs::SHIFTXB;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(addr_mod.get())
                | def.fields()[1].place(shift_in_zero.get())
                | def.fields()[2].place(src_row.get()),
            def,
        )
    }

    /// `CLREXPHIST`.
    pub const fn clrexphist() -> Instruction {
        let def = &defs::CLREXPHIST;
        Instruction::new(def.skeleton(), def)
    }

    /// `MVMUL_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Mvmul {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub broadcast_src_b_row: Bits<1>,
        pub addr_mod: Bits<3>,
        pub dst_row: Bits<10>,
    }

    impl Mvmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Mvmul {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            broadcast_src_b_row: Bits::ZERO,
            addr_mod: Bits::ZERO,
            dst_row: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::MVMUL;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.broadcast_src_b_row.get())
                    | def.fields()[3].place(self.addr_mod.get())
                    | def.fields()[4].place(self.dst_row.get()),
                def,
            )
        }
    }

    /// `DOTPV_BH`.
    pub const fn dotpv(
        flip_src_b: Bits<1>,
        flip_src_a: Bits<1>,
        addr_mod: Bits<3>,
        dst_row: Bits<10>,
    ) -> Instruction {
        let def = &defs::DOTPV;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(flip_src_b.get())
                | def.fields()[1].place(flip_src_a.get())
                | def.fields()[2].place(addr_mod.get())
                | def.fields()[3].place(dst_row.get()),
            def,
        )
    }

    /// `GAPOOL_BH`.
    pub const fn gapool(
        flip_src_b: Bits<1>,
        flip_src_a: Bits<1>,
        addr_mod: Bits<3>,
        dst_row: Bits<10>,
    ) -> Instruction {
        let def = &defs::GAPOOL;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(flip_src_b.get())
                | def.fields()[1].place(flip_src_a.get())
                | def.fields()[2].place(addr_mod.get())
                | def.fields()[3].place(dst_row.get()),
            def,
        )
    }

    /// `CLEARDVALID`.
    pub const fn cleardvalid(
        flip_src_b: Bits<1>,
        flip_src_a: Bits<1>,
        keep_reading_same_src: Bits<1>,
        reset: Bits<1>,
    ) -> Instruction {
        let def = &defs::CLEARDVALID;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(flip_src_b.get())
                | def.fields()[1].place(flip_src_a.get())
                | def.fields()[2].place(keep_reading_same_src.get())
                | def.fields()[3].place(reset.get()),
            def,
        )
    }

    /// `SETRWC`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Setrwc {
        pub flip_src_b: Bits<1>,
        pub flip_src_a: Bits<1>,
        pub dst_cto_cr: Bits<1>,
        pub dst_cr: Bits<1>,
        pub src_b_cr: Bits<1>,
        pub src_a_cr: Bits<1>,
        pub dst_val: Bits<4>,
        pub src_b_val: Bits<4>,
        pub src_a_val: Bits<4>,
        pub fidelity: Bits<1>,
        pub dst: Bits<1>,
        pub src_b: Bits<1>,
        pub src_a: Bits<1>,
    }

    impl Setrwc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Setrwc {
            flip_src_b: Bits::ZERO,
            flip_src_a: Bits::ZERO,
            dst_cto_cr: Bits::ZERO,
            dst_cr: Bits::ZERO,
            src_b_cr: Bits::ZERO,
            src_a_cr: Bits::ZERO,
            dst_val: Bits::ZERO,
            src_b_val: Bits::ZERO,
            src_a_val: Bits::ZERO,
            fidelity: Bits::ZERO,
            dst: Bits::ZERO,
            src_b: Bits::ZERO,
            src_a: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SETRWC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.flip_src_b.get())
                    | def.fields()[1].place(self.flip_src_a.get())
                    | def.fields()[2].place(self.dst_cto_cr.get())
                    | def.fields()[3].place(self.dst_cr.get())
                    | def.fields()[4].place(self.src_b_cr.get())
                    | def.fields()[5].place(self.src_a_cr.get())
                    | def.fields()[6].place(self.dst_val.get())
                    | def.fields()[7].place(self.src_b_val.get())
                    | def.fields()[8].place(self.src_a_val.get())
                    | def.fields()[9].place(self.fidelity.get())
                    | def.fields()[10].place(self.dst.get())
                    | def.fields()[11].place(self.src_b.get())
                    | def.fields()[12].place(self.src_a.get()),
                def,
            )
        }
    }

    /// `INCRWC`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Incrwc {
        pub dst_cr: Bits<1>,
        pub src_b_cr: Bits<1>,
        pub src_a_cr: Bits<1>,
        pub dst_inc: Bits<4>,
        pub src_b_inc: Bits<4>,
        pub src_a_inc: Bits<4>,
    }

    impl Incrwc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Incrwc {
            dst_cr: Bits::ZERO,
            src_b_cr: Bits::ZERO,
            src_a_cr: Bits::ZERO,
            dst_inc: Bits::ZERO,
            src_b_inc: Bits::ZERO,
            src_a_inc: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::INCRWC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.dst_cr.get())
                    | def.fields()[1].place(self.src_b_cr.get())
                    | def.fields()[2].place(self.src_a_cr.get())
                    | def.fields()[3].place(self.dst_inc.get())
                    | def.fields()[4].place(self.src_b_inc.get())
                    | def.fields()[5].place(self.src_a_inc.get()),
                def,
            )
        }
    }

    /// `LOADIND`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Loadind {
        pub size: Bits<2>,
        pub offset_half_reg: Bits<7>,
        pub offset_increment: Bits<2>,
        pub result_reg: Bits<6>,
        pub addr_reg: Bits<6>,
    }

    impl Loadind {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Loadind {
            size: Bits::ZERO,
            offset_half_reg: Bits::ZERO,
            offset_increment: Bits::ZERO,
            result_reg: Bits::ZERO,
            addr_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::LOADIND;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.size.get())
                    | def.fields()[1].place(self.offset_half_reg.get())
                    | def.fields()[2].place(self.offset_increment.get())
                    | def.fields()[3].place(self.result_reg.get())
                    | def.fields()[4].place(self.addr_reg.get()),
                def,
            )
        }
    }

    /// `STOREIND_L1`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct StoreindL1 {
        pub size: Bits<2>,
        pub offset_half_reg: Bits<7>,
        pub offset_increment: Bits<2>,
        pub data_reg: Bits<6>,
        pub addr_reg: Bits<6>,
    }

    impl StoreindL1 {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = StoreindL1 {
            size: Bits::ZERO,
            offset_half_reg: Bits::ZERO,
            offset_increment: Bits::ZERO,
            data_reg: Bits::ZERO,
            addr_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::STOREIND_L1;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.size.get())
                    | def.fields()[1].place(self.offset_half_reg.get())
                    | def.fields()[2].place(self.offset_increment.get())
                    | def.fields()[3].place(self.data_reg.get())
                    | def.fields()[4].place(self.addr_reg.get()),
                def,
            )
        }
    }

    /// `STOREIND_MMIO`.
    pub const fn storeind_mmio(
        offset_half_reg: Bits<7>,
        offset_increment: Bits<2>,
        data_reg: Bits<6>,
        addr_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::STOREIND_MMIO;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(offset_half_reg.get())
                | def.fields()[1].place(offset_increment.get())
                | def.fields()[2].place(data_reg.get())
                | def.fields()[3].place(addr_reg.get()),
            def,
        )
    }

    /// `STOREIND_Src`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct StoreindSrc {
        pub store_to_src_b: Bits<1>,
        pub offset_half_reg: Bits<7>,
        pub offset_increment: Bits<2>,
        pub data_reg: Bits<6>,
        pub addr_reg: Bits<6>,
    }

    impl StoreindSrc {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = StoreindSrc {
            store_to_src_b: Bits::ZERO,
            offset_half_reg: Bits::ZERO,
            offset_increment: Bits::ZERO,
            data_reg: Bits::ZERO,
            addr_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::STOREIND_Src;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.store_to_src_b.get())
                    | def.fields()[1].place(self.offset_half_reg.get())
                    | def.fields()[2].place(self.offset_increment.get())
                    | def.fields()[3].place(self.data_reg.get())
                    | def.fields()[4].place(self.addr_reg.get()),
                def,
            )
        }
    }

    /// `LOADREG`.
    pub const fn loadreg(result_reg: Bits<6>, addr_lo: Bits<18>) -> Instruction {
        let def = &defs::LOADREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(addr_lo.get()),
            def,
        )
    }

    /// `STOREREG`.
    pub const fn storereg(data_reg: Bits<6>, addr_lo: Bits<18>) -> Instruction {
        let def = &defs::STOREREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(data_reg.get())
                | def.fields()[1].place(addr_lo.get()),
            def,
        )
    }

    /// `FLUSHDMA`.
    pub const fn flushdma(condition_mask: Bits<4>) -> Instruction {
        let def = &defs::FLUSHDMA;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(condition_mask.get()),
            def,
        )
    }

    /// `DMANOP`.
    pub const fn dmanop() -> Instruction {
        let def = &defs::DMANOP;
        Instruction::new(def.skeleton(), def)
    }

    /// `ADDDMAREG`.
    pub const fn adddmareg(
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::ADDDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_reg.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `ADDDMAREGi`.
    pub const fn adddmare_gi(
        result_reg: Bits<6>,
        right_imm6: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::ADDDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_imm6.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `SUBDMAREG`.
    pub const fn subdmareg(
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::SUBDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_reg.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `SUBDMAREGi`.
    pub const fn subdmare_gi(
        result_reg: Bits<6>,
        right_imm6: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::SUBDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_imm6.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `MULDMAREG`.
    pub const fn muldmareg(
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::MULDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_reg.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `MULDMAREGi`.
    pub const fn muldmare_gi(
        result_reg: Bits<6>,
        right_imm6: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::MULDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(result_reg.get())
                | def.fields()[1].place(right_imm6.get())
                | def.fields()[2].place(left_reg.get()),
            def,
        )
    }

    /// `BITWOPDMAREG`.
    pub const fn bitwopdmareg(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::BITWOPDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_reg.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `BITWOPDMAREGi`.
    pub const fn bitwopdmare_gi(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_imm6: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::BITWOPDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_imm6.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `SHIFTDMAREG`.
    pub const fn shiftdmareg(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::SHIFTDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_reg.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `SHIFTDMAREGi`.
    pub const fn shiftdmare_gi(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_imm5: Bits<5>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::SHIFTDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_imm5.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `CMPDMAREG`.
    pub const fn cmpdmareg(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_reg: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::CMPDMAREG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_reg.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `CMPDMAREGi`.
    pub const fn cmpdmare_gi(
        mode: Bits<3>,
        result_reg: Bits<6>,
        right_imm6: Bits<6>,
        left_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::CMPDMAREGi;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(mode.get())
                | def.fields()[1].place(result_reg.get())
                | def.fields()[2].place(right_imm6.get())
                | def.fields()[3].place(left_reg.get()),
            def,
        )
    }

    /// `ATGETM`.
    pub const fn atgetm(index: Bits<16>) -> Instruction {
        let def = &defs::ATGETM;
        Instruction::new(def.skeleton() | def.fields()[0].place(index.get()), def)
    }

    /// `ATRELM`.
    pub const fn atrelm(index: Bits<16>) -> Instruction {
        let def = &defs::ATRELM;
        Instruction::new(def.skeleton() | def.fields()[0].place(index.get()), def)
    }

    /// `ATINCGET`.
    pub const fn atincget(
        int_width: Bits<5>,
        ofs: Bits<2>,
        in_out_reg: Bits<6>,
        addr_reg: Bits<6>,
    ) -> Instruction {
        let def = &defs::ATINCGET;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(int_width.get())
                | def.fields()[1].place(ofs.get())
                | def.fields()[2].place(in_out_reg.get())
                | def.fields()[3].place(addr_reg.get()),
            def,
        )
    }

    /// `ATINCGETPTR`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Atincgetptr {
        pub no_incr: Bits<1>,
        pub incr_log2: Bits<4>,
        pub int_width: Bits<4>,
        pub ofs: Bits<2>,
        pub result_reg: Bits<6>,
        pub addr_reg: Bits<6>,
    }

    impl Atincgetptr {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Atincgetptr {
            no_incr: Bits::ZERO,
            incr_log2: Bits::ZERO,
            int_width: Bits::ZERO,
            ofs: Bits::ZERO,
            result_reg: Bits::ZERO,
            addr_reg: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::ATINCGETPTR;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.no_incr.get())
                    | def.fields()[1].place(self.incr_log2.get())
                    | def.fields()[2].place(self.int_width.get())
                    | def.fields()[3].place(self.ofs.get())
                    | def.fields()[4].place(self.result_reg.get())
                    | def.fields()[5].place(self.addr_reg.get()),
                def,
            )
        }
    }

    /// `SFPLOAD_BH`.
    pub const fn sfpload(
        vd: Bits<4>,
        mod0: Bits<4>,
        addr_mod: Bits<3>,
        imm10: Bits<10>,
    ) -> Instruction {
        let def = &defs::SFPLOAD;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vd.get())
                | def.fields()[1].place(mod0.get())
                | def.fields()[2].place(addr_mod.get())
                | def.fields()[3].place(imm10.get()),
            def,
        )
    }

    /// `SFPLOADMACRO_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfploadmacro {
        pub macro_index: Bits<2>,
        pub vd_lo: Bits<2>,
        pub mod0: Bits<4>,
        pub addr_mod: Bits<3>,
        pub imm9: Bits<9>,
        pub vd_hi: Bits<1>,
    }

    impl Sfploadmacro {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfploadmacro {
            macro_index: Bits::ZERO,
            vd_lo: Bits::ZERO,
            mod0: Bits::ZERO,
            addr_mod: Bits::ZERO,
            imm9: Bits::ZERO,
            vd_hi: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPLOADMACRO;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.macro_index.get())
                    | def.fields()[1].place(self.vd_lo.get())
                    | def.fields()[2].place(self.mod0.get())
                    | def.fields()[3].place(self.addr_mod.get())
                    | def.fields()[4].place(self.imm9.get())
                    | def.fields()[5].place(self.vd_hi.get()),
                def,
            )
        }
    }

    /// `SFPSTORE_BH`.
    pub const fn sfpstore(
        vd: Bits<4>,
        mod0: Bits<4>,
        addr_mod: Bits<3>,
        imm10: Bits<10>,
    ) -> Instruction {
        let def = &defs::SFPSTORE;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vd.get())
                | def.fields()[1].place(mod0.get())
                | def.fields()[2].place(addr_mod.get())
                | def.fields()[3].place(imm10.get()),
            def,
        )
    }

    /// `MOP`.
    pub const fn mop(template: Bits<1>, count1: Bits<7>, mask_lo: Bits<16>) -> Instruction {
        let def = &defs::MOP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(template.get())
                | def.fields()[1].place(count1.get())
                | def.fields()[2].place(mask_lo.get()),
            def,
        )
    }

    /// `MOP_CFG`.
    pub const fn mop_cfg(mask_hi: Bits<16>) -> Instruction {
        let def = &defs::MOP_CFG;
        Instruction::new(def.skeleton() | def.fields()[0].place(mask_hi.get()), def)
    }

    /// `SFPLOADI`.
    pub const fn sfploadi(vd: Bits<4>, mod0: Bits<4>, imm16: Bits<16>) -> Instruction {
        let def = &defs::SFPLOADI;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vd.get())
                | def.fields()[1].place(mod0.get())
                | def.fields()[2].place(imm16.get()),
            def,
        )
    }

    /// `SFPIADD`.
    pub const fn sfpiadd(imm12: Bits<12>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPIADD;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm12.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPSWAP`.
    pub const fn sfpswap(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSWAP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPCONFIG`.
    pub const fn sfpconfig(imm16: Bits<16>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPCONFIG;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm16.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPMAD`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmad {
        pub va: Bits<4>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub mod1: Bits<4>,
    }

    impl Sfpmad {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmad {
            va: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPMAD;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.va.get())
                    | def.fields()[1].place(self.vb.get())
                    | def.fields()[2].place(self.vc.get())
                    | def.fields()[3].place(self.vd.get())
                    | def.fields()[4].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPADD`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpadd {
        pub va: Bits<4>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub mod1: Bits<4>,
    }

    impl Sfpadd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpadd {
            va: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPADD;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.va.get())
                    | def.fields()[1].place(self.vb.get())
                    | def.fields()[2].place(self.vc.get())
                    | def.fields()[3].place(self.vd.get())
                    | def.fields()[4].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPMUL`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmul {
        pub va: Bits<4>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub mod1: Bits<4>,
    }

    impl Sfpmul {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmul {
            va: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPMUL;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.va.get())
                    | def.fields()[1].place(self.vb.get())
                    | def.fields()[2].place(self.vc.get())
                    | def.fields()[3].place(self.vd.get())
                    | def.fields()[4].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPLUT`.
    pub const fn sfplut(vd: Bits<4>, mod0: Bits<4>) -> Instruction {
        let def = &defs::SFPLUT;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(vd.get()) | def.fields()[1].place(mod0.get()),
            def,
        )
    }

    /// `SFPMULI`.
    pub const fn sfpmuli(imm16: Bits<16>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPMULI;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm16.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPADDI`.
    pub const fn sfpaddi(imm16: Bits<16>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPADDI;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm16.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPDIVP2`.
    pub const fn sfpdivp2(imm8: Bits<8>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPDIVP2;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm8.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPEXEXP`.
    pub const fn sfpexexp(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPEXEXP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPEXMAN`.
    pub const fn sfpexman(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPEXMAN;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPSHFT`.
    pub const fn sfpshft(imm12: Bits<12>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSHFT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm12.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPSETCC`.
    pub const fn sfpsetcc(imm1: Bits<1>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSETCC;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm1.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPMOV`.
    pub const fn sfpmov(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPMOV;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPABS`.
    pub const fn sfpabs(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPABS;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPAND_BH`.
    pub const fn sfpand(vb: Bits<4>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPAND;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vb.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPOR_BH`.
    pub const fn sfpor(vb: Bits<4>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPOR;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vb.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPNOT`.
    pub const fn sfpnot(vc: Bits<4>, vd: Bits<4>) -> Instruction {
        let def = &defs::SFPNOT;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(vc.get()) | def.fields()[1].place(vd.get()),
            def,
        )
    }

    /// `SFPLZ`.
    pub const fn sfplz(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPLZ;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPSETEXP`.
    pub const fn sfpsetexp(imm8: Bits<8>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSETEXP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm8.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPSETMAN`.
    pub const fn sfpsetman(
        imm12: Bits<12>,
        vc: Bits<4>,
        vd: Bits<4>,
        mod1: Bits<4>,
    ) -> Instruction {
        let def = &defs::SFPSETMAN;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm12.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPPUSHC_BH`.
    pub const fn sfppushc(vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPPUSHC;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(vd.get()) | def.fields()[1].place(mod1.get()),
            def,
        )
    }

    /// `SFPPOPC`.
    pub const fn sfppopc(vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPPOPC;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(vd.get()) | def.fields()[1].place(mod1.get()),
            def,
        )
    }

    /// `SFPSETSGN`.
    pub const fn sfpsetsgn(imm1: Bits<1>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPSETSGN;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm1.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `SFPENCC`.
    pub const fn sfpencc(imm2: Bits<2>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPENCC;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(imm2.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPCOMPC`.
    pub const fn sfpcompc(vd: Bits<4>) -> Instruction {
        let def = &defs::SFPCOMPC;
        Instruction::new(def.skeleton() | def.fields()[0].place(vd.get()), def)
    }

    /// `SFPTRANSP`.
    pub const fn sfptransp(vd: Bits<4>) -> Instruction {
        let def = &defs::SFPTRANSP;
        Instruction::new(def.skeleton() | def.fields()[0].place(vd.get()), def)
    }

    /// `SFPXOR`.
    pub const fn sfpxor(vc: Bits<4>, vd: Bits<4>) -> Instruction {
        let def = &defs::SFPXOR;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(vc.get()) | def.fields()[1].place(vd.get()),
            def,
        )
    }

    /// `SFPSTOCHRND_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpstochrnd {
        pub rounding_mode: Bits<2>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub mod1: Bits<3>,
    }

    impl Sfpstochrnd {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpstochrnd {
            rounding_mode: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPSTOCHRND;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.rounding_mode.get())
                    | def.fields()[1].place(self.vb.get())
                    | def.fields()[2].place(self.vc.get())
                    | def.fields()[3].place(self.vd.get())
                    | def.fields()[4].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPSTOCHRNDi_BH`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct SfpstochrnDi {
        pub rounding_mode: Bits<2>,
        pub imm5: Bits<5>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub use_imm5: Bits<1>,
        pub mod1: Bits<3>,
    }

    impl SfpstochrnDi {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = SfpstochrnDi {
            rounding_mode: Bits::ZERO,
            imm5: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            use_imm5: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPSTOCHRNDi;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.rounding_mode.get())
                    | def.fields()[1].place(self.imm5.get())
                    | def.fields()[2].place(self.vb.get())
                    | def.fields()[3].place(self.vc.get())
                    | def.fields()[4].place(self.vd.get())
                    | def.fields()[5].place(self.use_imm5.get())
                    | def.fields()[6].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPNOP`.
    pub const fn sfpnop() -> Instruction {
        let def = &defs::SFPNOP;
        Instruction::new(def.skeleton(), def)
    }

    /// `SFPCAST`.
    pub const fn sfpcast(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPCAST;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPLE`.
    pub const fn sfple(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPLE;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPGT`.
    pub const fn sfpgt(vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPGT;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vc.get())
                | def.fields()[1].place(vd.get())
                | def.fields()[2].place(mod1.get()),
            def,
        )
    }

    /// `SFPMUL24`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Sfpmul24 {
        pub va: Bits<4>,
        pub vb: Bits<4>,
        pub vc: Bits<4>,
        pub vd: Bits<4>,
        pub mod1: Bits<4>,
    }

    impl Sfpmul24 {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = Sfpmul24 {
            va: Bits::ZERO,
            vb: Bits::ZERO,
            vc: Bits::ZERO,
            vd: Bits::ZERO,
            mod1: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::SFPMUL24;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.va.get())
                    | def.fields()[1].place(self.vb.get())
                    | def.fields()[2].place(self.vc.get())
                    | def.fields()[3].place(self.vd.get())
                    | def.fields()[4].place(self.mod1.get()),
                def,
            )
        }
    }

    /// `SFPARECIP`.
    pub const fn sfparecip(vb: Bits<4>, vc: Bits<4>, vd: Bits<4>, mod1: Bits<4>) -> Instruction {
        let def = &defs::SFPARECIP;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(vb.get())
                | def.fields()[1].place(vc.get())
                | def.fields()[2].place(vd.get())
                | def.fields()[3].place(mod1.get()),
            def,
        )
    }

    /// `UNPACR_Regular`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct UnpacrRegular {
        pub which_unpacker: Bits<1>,
        pub ch1_y_inc: Bits<2>,
        pub ch1_z_inc: Bits<2>,
        pub ch0_y_inc: Bits<2>,
        pub ch0_z_inc: Bits<2>,
        pub context_number: Bits<3>,
        pub context_adc: Bits<2>,
        pub multi_context_mode: Bits<1>,
        pub flip_src: Bits<1>,
        pub all_datums_are_zero: Bits<1>,
        pub use_context_counter: Bits<1>,
        pub row_search: Bits<1>,
    }

    impl UnpacrRegular {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = UnpacrRegular {
            which_unpacker: Bits::ZERO,
            ch1_y_inc: Bits::ZERO,
            ch1_z_inc: Bits::ZERO,
            ch0_y_inc: Bits::ZERO,
            ch0_z_inc: Bits::ZERO,
            context_number: Bits::ZERO,
            context_adc: Bits::ZERO,
            multi_context_mode: Bits::ZERO,
            flip_src: Bits::ZERO,
            all_datums_are_zero: Bits::ZERO,
            use_context_counter: Bits::ZERO,
            row_search: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::UNPACR_Regular;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.which_unpacker.get())
                    | def.fields()[1].place(self.ch1_y_inc.get())
                    | def.fields()[2].place(self.ch1_z_inc.get())
                    | def.fields()[3].place(self.ch0_y_inc.get())
                    | def.fields()[4].place(self.ch0_z_inc.get())
                    | def.fields()[5].place(self.context_number.get())
                    | def.fields()[6].place(self.context_adc.get())
                    | def.fields()[7].place(self.multi_context_mode.get())
                    | def.fields()[8].place(self.flip_src.get())
                    | def.fields()[9].place(self.all_datums_are_zero.get())
                    | def.fields()[10].place(self.use_context_counter.get())
                    | def.fields()[11].place(self.row_search.get()),
                def,
            )
        }
    }

    /// `UNPACR_IncrementContextCounter`.
    pub const fn unpacr_increment_context_counter(which_unpacker: Bits<1>) -> Instruction {
        let def = &defs::UNPACR_IncrementContextCounter;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(which_unpacker.get()),
            def,
        )
    }

    /// `UNPACR_FlushCache`.
    pub const fn unpacr_flush_cache(
        which_unpacker: Bits<1>,
        multi_context_mode: Bits<1>,
    ) -> Instruction {
        let def = &defs::UNPACR_FlushCache;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(which_unpacker.get())
                | def.fields()[1].place(multi_context_mode.get()),
            def,
        )
    }

    /// `UNPACR_NOP_OverlayClear0`.
    pub const fn unpacr_nop_overlay_clear0(which_unpacker: Bits<1>) -> Instruction {
        let def = &defs::UNPACR_NOP_OverlayClear0;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(which_unpacker.get()),
            def,
        )
    }

    /// `UNPACR_NOP_OverlayClear3`.
    pub const fn unpacr_nop_overlay_clear3(
        which_unpacker: Bits<1>,
        which_stream: Bits<6>,
        clear_count: Bits<11>,
    ) -> Instruction {
        let def = &defs::UNPACR_NOP_OverlayClear3;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(which_unpacker.get())
                | def.fields()[1].place(which_stream.get())
                | def.fields()[2].place(clear_count.get()),
            def,
        )
    }

    /// `UNPACR_NOP_Nop`.
    pub const fn unpacr_nop_nop(which_unpacker: Bits<1>) -> Instruction {
        let def = &defs::UNPACR_NOP_Nop;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(which_unpacker.get()),
            def,
        )
    }

    /// `UNPACR_NOP_SETREG`'s operands, by name.
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct UnpacrNopSetreg {
        pub which_unpacker: Bits<1>,
        pub addr_sel: Bits<1>,
        pub addr_mid: Bits<6>,
        pub value11: Bits<11>,
        pub accumulate: Bits<1>,
    }

    impl UnpacrNopSetreg {
        /// Every operand zero. Fixed bits are added by [`Self::encode`].
        pub const ZERO: Self = UnpacrNopSetreg {
            which_unpacker: Bits::ZERO,
            addr_sel: Bits::ZERO,
            addr_mid: Bits::ZERO,
            value11: Bits::ZERO,
            accumulate: Bits::ZERO,
        };

        pub const fn encode(self) -> Instruction {
            let def = &defs::UNPACR_NOP_SETREG;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(self.which_unpacker.get())
                    | def.fields()[1].place(self.addr_sel.get())
                    | def.fields()[2].place(self.addr_mid.get())
                    | def.fields()[3].place(self.value11.get())
                    | def.fields()[4].place(self.accumulate.get()),
                def,
            )
        }
    }

    /// `UNPACR_NOP_SETDVALID_BH`.
    pub const fn unpacr_nop_setdvalid(which_unpacker: Bits<1>) -> Instruction {
        let def = &defs::UNPACR_NOP_SETDVALID;
        Instruction::new(
            def.skeleton() | def.fields()[0].place(which_unpacker.get()),
            def,
        )
    }

    /// `UNPACR_NOP_ZEROSRC_BH`.
    pub const fn unpacr_nop_zerosrc(
        which_unpacker: Bits<1>,
        wait_like_unpacr: Bits<1>,
        both_banks: Bits<1>,
        negative_inf_src_a: Bits<2>,
    ) -> Instruction {
        let def = &defs::UNPACR_NOP_ZEROSRC;
        Instruction::new(
            def.skeleton()
                | def.fields()[0].place(which_unpacker.get())
                | def.fields()[1].place(wait_like_unpacr.get())
                | def.fields()[2].place(both_banks.get())
                | def.fields()[3].place(negative_inf_src_a.get()),
            def,
        )
    }

    /// Encoders for the forms Blackhole replaces. Reaching one has to be
    /// deliberate.
    pub mod wormhole {
        use super::super::*;

        /// `STALLWAIT`.
        pub const fn stallwait(block_mask: Bits<9>, condition_mask: Bits<15>) -> Instruction {
            let def = &defs::wormhole::STALLWAIT;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(block_mask.get())
                    | def.fields()[1].place(condition_mask.get()),
                def,
            )
        }

        /// `PACR`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Pacr {
            pub addr_mod: Bits<2>,
            pub zero_write: Bits<1>,
            pub packer_mask: Bits<4>,
            pub ovrd_thread_id: Bits<1>,
            pub concat: Bits<1>,
            pub flush: Bits<1>,
            pub last: Bits<1>,
        }

        impl Pacr {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Pacr {
                addr_mod: Bits::ZERO,
                zero_write: Bits::ZERO,
                packer_mask: Bits::ZERO,
                ovrd_thread_id: Bits::ZERO,
                concat: Bits::ZERO,
                flush: Bits::ZERO,
                last: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::PACR;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.addr_mod.get())
                        | def.fields()[1].place(self.zero_write.get())
                        | def.fields()[2].place(self.packer_mask.get())
                        | def.fields()[3].place(self.ovrd_thread_id.get())
                        | def.fields()[4].place(self.concat.get())
                        | def.fields()[5].place(self.flush.get())
                        | def.fields()[6].place(self.last.get()),
                    def,
                )
            }
        }

        /// `SFPLUTFP32`.
        pub const fn sfplutfp32(vd: Bits<4>, mod1: Bits<4>) -> Instruction {
            let def = &defs::wormhole::SFPLUTFP32;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(vd.get())
                    | def.fields()[1].place(mod1.get()),
                def,
            )
        }

        /// `MOVD2A`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movd2A {
            pub use_dst32b_lo: Bits<1>,
            pub src_row: Bits<6>,
            pub addr_mod: Bits<2>,
            pub move4_rows: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Movd2A {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movd2A {
                use_dst32b_lo: Bits::ZERO,
                src_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                move4_rows: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MOVD2A;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b_lo.get())
                        | def.fields()[1].place(self.src_row.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.move4_rows.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `MOVD2B`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movd2B {
            pub use_dst32b_lo: Bits<1>,
            pub src_row: Bits<6>,
            pub addr_mod: Bits<2>,
            pub move4_rows: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Movd2B {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movd2B {
                use_dst32b_lo: Bits::ZERO,
                src_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                move4_rows: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MOVD2B;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b_lo.get())
                        | def.fields()[1].place(self.src_row.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.move4_rows.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `MOVB2A`.
        pub const fn movb2_a(
            src_a_row: Bits<6>,
            addr_mod: Bits<2>,
            move4_rows: Bits<1>,
            src_b_row: Bits<6>,
        ) -> Instruction {
            let def = &defs::wormhole::MOVB2A;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(src_a_row.get())
                    | def.fields()[1].place(addr_mod.get())
                    | def.fields()[2].place(move4_rows.get())
                    | def.fields()[3].place(src_b_row.get()),
                def,
            )
        }

        /// `MOVDBGA2D`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movdbga2D {
            pub use_dst32b_lo: Bits<1>,
            pub src_row: Bits<6>,
            pub addr_mod: Bits<2>,
            pub move8_rows: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Movdbga2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movdbga2D {
                use_dst32b_lo: Bits::ZERO,
                src_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                move8_rows: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MOVDBGA2D;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b_lo.get())
                        | def.fields()[1].place(self.src_row.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.move8_rows.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `MOVA2D`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Mova2D {
            pub use_dst32b_lo: Bits<1>,
            pub src_row: Bits<6>,
            pub addr_mod: Bits<2>,
            pub move8_rows: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Mova2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Mova2D {
                use_dst32b_lo: Bits::ZERO,
                src_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                move8_rows: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MOVA2D;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b_lo.get())
                        | def.fields()[1].place(self.src_row.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.move8_rows.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `MOVB2D`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Movb2D {
            pub use_dst32b_lo: Bits<1>,
            pub src_row: Bits<6>,
            pub addr_mod: Bits<2>,
            pub move4_rows: Bits<1>,
            pub broadcast1_row_to8: Bits<1>,
            pub broadcast_col0: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Movb2D {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Movb2D {
                use_dst32b_lo: Bits::ZERO,
                src_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                move4_rows: Bits::ZERO,
                broadcast1_row_to8: Bits::ZERO,
                broadcast_col0: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MOVB2D;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b_lo.get())
                        | def.fields()[1].place(self.src_row.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.move4_rows.get())
                        | def.fields()[4].place(self.broadcast1_row_to8.get())
                        | def.fields()[5].place(self.broadcast_col0.get())
                        | def.fields()[6].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `ELWMUL`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwmul {
            pub flip_src_b: Bits<1>,
            pub flip_src_a: Bits<1>,
            pub broadcast_src_b_row: Bits<1>,
            pub broadcast_src_b_col0: Bits<1>,
            pub addr_mod: Bits<2>,
            pub dst_row: Bits<10>,
        }

        impl Elwmul {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwmul {
                flip_src_b: Bits::ZERO,
                flip_src_a: Bits::ZERO,
                broadcast_src_b_row: Bits::ZERO,
                broadcast_src_b_col0: Bits::ZERO,
                addr_mod: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::ELWMUL;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.flip_src_b.get())
                        | def.fields()[1].place(self.flip_src_a.get())
                        | def.fields()[2].place(self.broadcast_src_b_row.get())
                        | def.fields()[3].place(self.broadcast_src_b_col0.get())
                        | def.fields()[4].place(self.addr_mod.get())
                        | def.fields()[5].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `ELWADD`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwadd {
            pub flip_src_b: Bits<1>,
            pub flip_src_a: Bits<1>,
            pub add_dst: Bits<1>,
            pub broadcast_src_b_row: Bits<1>,
            pub broadcast_src_b_col0: Bits<1>,
            pub addr_mod: Bits<2>,
            pub dst_row: Bits<10>,
        }

        impl Elwadd {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwadd {
                flip_src_b: Bits::ZERO,
                flip_src_a: Bits::ZERO,
                add_dst: Bits::ZERO,
                broadcast_src_b_row: Bits::ZERO,
                broadcast_src_b_col0: Bits::ZERO,
                addr_mod: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::ELWADD;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.flip_src_b.get())
                        | def.fields()[1].place(self.flip_src_a.get())
                        | def.fields()[2].place(self.add_dst.get())
                        | def.fields()[3].place(self.broadcast_src_b_row.get())
                        | def.fields()[4].place(self.broadcast_src_b_col0.get())
                        | def.fields()[5].place(self.addr_mod.get())
                        | def.fields()[6].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `ELWSUB`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Elwsub {
            pub flip_src_b: Bits<1>,
            pub flip_src_a: Bits<1>,
            pub add_dst: Bits<1>,
            pub broadcast_src_b_row: Bits<1>,
            pub broadcast_src_b_col0: Bits<1>,
            pub addr_mod: Bits<2>,
            pub dst_row: Bits<10>,
        }

        impl Elwsub {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Elwsub {
                flip_src_b: Bits::ZERO,
                flip_src_a: Bits::ZERO,
                add_dst: Bits::ZERO,
                broadcast_src_b_row: Bits::ZERO,
                broadcast_src_b_col0: Bits::ZERO,
                addr_mod: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::ELWSUB;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.flip_src_b.get())
                        | def.fields()[1].place(self.flip_src_a.get())
                        | def.fields()[2].place(self.add_dst.get())
                        | def.fields()[3].place(self.broadcast_src_b_row.get())
                        | def.fields()[4].place(self.broadcast_src_b_col0.get())
                        | def.fields()[5].place(self.addr_mod.get())
                        | def.fields()[6].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `GMPOOL`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Gmpool {
            pub flip_src_b: Bits<1>,
            pub flip_src_a: Bits<1>,
            pub addr_mod: Bits<2>,
            pub arg_max: Bits<1>,
            pub dst_row: Bits<10>,
        }

        impl Gmpool {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Gmpool {
                flip_src_b: Bits::ZERO,
                flip_src_a: Bits::ZERO,
                addr_mod: Bits::ZERO,
                arg_max: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::GMPOOL;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.flip_src_b.get())
                        | def.fields()[1].place(self.flip_src_a.get())
                        | def.fields()[2].place(self.addr_mod.get())
                        | def.fields()[3].place(self.arg_max.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `ZEROACC`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Zeroacc {
            pub use_dst32b: Bits<1>,
            pub mode: Bits<2>,
            pub revert: Bits<1>,
            pub addr_mod: Bits<2>,
            pub imm10: Bits<10>,
        }

        impl Zeroacc {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Zeroacc {
                use_dst32b: Bits::ZERO,
                mode: Bits::ZERO,
                revert: Bits::ZERO,
                addr_mod: Bits::ZERO,
                imm10: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::ZEROACC;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.use_dst32b.get())
                        | def.fields()[1].place(self.mode.get())
                        | def.fields()[2].place(self.revert.get())
                        | def.fields()[3].place(self.addr_mod.get())
                        | def.fields()[4].place(self.imm10.get()),
                    def,
                )
            }
        }

        /// `SHIFTXB`.
        pub const fn shiftxb(
            addr_mod: Bits<2>,
            shift_in_zero: Bits<1>,
            src_row: Bits<6>,
        ) -> Instruction {
            let def = &defs::wormhole::SHIFTXB;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(addr_mod.get())
                    | def.fields()[1].place(shift_in_zero.get())
                    | def.fields()[2].place(src_row.get()),
                def,
            )
        }

        /// `MVMUL`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Mvmul {
            pub flip_src_b: Bits<1>,
            pub flip_src_a: Bits<1>,
            pub broadcast_src_b_row: Bits<1>,
            pub addr_mod: Bits<2>,
            pub dst_row: Bits<10>,
        }

        impl Mvmul {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Mvmul {
                flip_src_b: Bits::ZERO,
                flip_src_a: Bits::ZERO,
                broadcast_src_b_row: Bits::ZERO,
                addr_mod: Bits::ZERO,
                dst_row: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::MVMUL;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.flip_src_b.get())
                        | def.fields()[1].place(self.flip_src_a.get())
                        | def.fields()[2].place(self.broadcast_src_b_row.get())
                        | def.fields()[3].place(self.addr_mod.get())
                        | def.fields()[4].place(self.dst_row.get()),
                    def,
                )
            }
        }

        /// `DOTPV`.
        pub const fn dotpv(
            flip_src_b: Bits<1>,
            flip_src_a: Bits<1>,
            addr_mod: Bits<2>,
            dst_row: Bits<10>,
        ) -> Instruction {
            let def = &defs::wormhole::DOTPV;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(flip_src_b.get())
                    | def.fields()[1].place(flip_src_a.get())
                    | def.fields()[2].place(addr_mod.get())
                    | def.fields()[3].place(dst_row.get()),
                def,
            )
        }

        /// `GAPOOL`.
        pub const fn gapool(
            flip_src_b: Bits<1>,
            flip_src_a: Bits<1>,
            addr_mod: Bits<2>,
            dst_row: Bits<10>,
        ) -> Instruction {
            let def = &defs::wormhole::GAPOOL;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(flip_src_b.get())
                    | def.fields()[1].place(flip_src_a.get())
                    | def.fields()[2].place(addr_mod.get())
                    | def.fields()[3].place(dst_row.get()),
                def,
            )
        }

        /// `SFPLOAD`.
        pub const fn sfpload(
            vd: Bits<4>,
            mod0: Bits<4>,
            addr_mod: Bits<2>,
            imm10: Bits<10>,
        ) -> Instruction {
            let def = &defs::wormhole::SFPLOAD;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(vd.get())
                    | def.fields()[1].place(mod0.get())
                    | def.fields()[2].place(addr_mod.get())
                    | def.fields()[3].place(imm10.get()),
                def,
            )
        }

        /// `SFPLOADMACRO`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct Sfploadmacro {
            pub macro_index: Bits<2>,
            pub vd_lo: Bits<2>,
            pub mod0: Bits<4>,
            pub addr_mod: Bits<2>,
            pub imm9: Bits<9>,
            pub vd_hi: Bits<1>,
        }

        impl Sfploadmacro {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = Sfploadmacro {
                macro_index: Bits::ZERO,
                vd_lo: Bits::ZERO,
                mod0: Bits::ZERO,
                addr_mod: Bits::ZERO,
                imm9: Bits::ZERO,
                vd_hi: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::SFPLOADMACRO;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.macro_index.get())
                        | def.fields()[1].place(self.vd_lo.get())
                        | def.fields()[2].place(self.mod0.get())
                        | def.fields()[3].place(self.addr_mod.get())
                        | def.fields()[4].place(self.imm9.get())
                        | def.fields()[5].place(self.vd_hi.get()),
                    def,
                )
            }
        }

        /// `SFPSTORE`.
        pub const fn sfpstore(
            vd: Bits<4>,
            mod0: Bits<4>,
            addr_mod: Bits<2>,
            imm10: Bits<10>,
        ) -> Instruction {
            let def = &defs::wormhole::SFPSTORE;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(vd.get())
                    | def.fields()[1].place(mod0.get())
                    | def.fields()[2].place(addr_mod.get())
                    | def.fields()[3].place(imm10.get()),
                def,
            )
        }

        /// `SFPAND`.
        pub const fn sfpand(vc: Bits<4>, vd: Bits<4>) -> Instruction {
            let def = &defs::wormhole::SFPAND;
            Instruction::new(
                def.skeleton() | def.fields()[0].place(vc.get()) | def.fields()[1].place(vd.get()),
                def,
            )
        }

        /// `SFPOR`.
        pub const fn sfpor(vc: Bits<4>, vd: Bits<4>) -> Instruction {
            let def = &defs::wormhole::SFPOR;
            Instruction::new(
                def.skeleton() | def.fields()[0].place(vc.get()) | def.fields()[1].place(vd.get()),
                def,
            )
        }

        /// `SFPPUSHC`.
        pub const fn sfppushc(vd: Bits<4>) -> Instruction {
            let def = &defs::wormhole::SFPPUSHC;
            Instruction::new(def.skeleton() | def.fields()[0].place(vd.get()), def)
        }

        /// `SFPSTOCHRND`.
        pub const fn sfpstochrnd(
            rounding_mode: Bits<1>,
            vc: Bits<4>,
            vd: Bits<4>,
            mod1: Bits<3>,
        ) -> Instruction {
            let def = &defs::wormhole::SFPSTOCHRND;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(rounding_mode.get())
                    | def.fields()[1].place(vc.get())
                    | def.fields()[2].place(vd.get())
                    | def.fields()[3].place(mod1.get()),
                def,
            )
        }

        /// `SFPSTOCHRNDi`'s operands, by name.
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub struct SfpstochrnDi {
            pub rounding_mode: Bits<1>,
            pub imm5: Bits<5>,
            pub vb: Bits<4>,
            pub vc: Bits<4>,
            pub vd: Bits<4>,
            pub use_imm5: Bits<1>,
            pub mod1: Bits<3>,
        }

        impl SfpstochrnDi {
            /// Every operand zero. Fixed bits are added by [`Self::encode`].
            pub const ZERO: Self = SfpstochrnDi {
                rounding_mode: Bits::ZERO,
                imm5: Bits::ZERO,
                vb: Bits::ZERO,
                vc: Bits::ZERO,
                vd: Bits::ZERO,
                use_imm5: Bits::ZERO,
                mod1: Bits::ZERO,
            };

            pub const fn encode(self) -> Instruction {
                let def = &defs::wormhole::SFPSTOCHRNDi;
                Instruction::new(
                    def.skeleton()
                        | def.fields()[0].place(self.rounding_mode.get())
                        | def.fields()[1].place(self.imm5.get())
                        | def.fields()[2].place(self.vb.get())
                        | def.fields()[3].place(self.vc.get())
                        | def.fields()[4].place(self.vd.get())
                        | def.fields()[5].place(self.use_imm5.get())
                        | def.fields()[6].place(self.mod1.get()),
                    def,
                )
            }
        }

        /// `UNPACR_NOP_ZEROSRC`.
        pub const fn unpacr_nop_zerosrc(
            which_unpacker: Bits<1>,
            wait_like_unpacr: Bits<1>,
            both_banks: Bits<1>,
            negative_inf_src_a: Bits<1>,
        ) -> Instruction {
            let def = &defs::wormhole::UNPACR_NOP_ZEROSRC;
            Instruction::new(
                def.skeleton()
                    | def.fields()[0].place(which_unpacker.get())
                    | def.fields()[1].place(wait_like_unpacr.get())
                    | def.fields()[2].place(both_banks.get())
                    | def.fields()[3].place(negative_inf_src_a.get()),
                def,
            )
        }

        /// `UNPACR_NOP_SETDVALID`.
        pub const fn unpacr_nop_setdvalid(which_unpacker: Bits<1>) -> Instruction {
            let def = &defs::wormhole::UNPACR_NOP_SETDVALID;
            Instruction::new(
                def.skeleton() | def.fields()[0].place(which_unpacker.get()),
                def,
            )
        }
    }
}
