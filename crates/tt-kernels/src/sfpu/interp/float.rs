//! Floating-point arithmetic, and the instructions that take a float apart and put it together.

use tt_isa::numerics::fma_bh;
use tt_isa::numerics::sfpu::{
    arecip, arecip_mod1, cast_sm32_to_fp32_rne, lut, lut_index, lutfp32, lutfp32_mod1,
};
use tt_isa::numerics::stochastic::{self, Precision, Rounding};

use super::{InterpError, Site, Vector};

const SIGN: u32 = 0x8000_0000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Float {
    /// `SFPMAD`, and `SFPMUL` and `SFPADD`, which are the same operation.
    Mad {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPMULI`.
    MulI { imm16: u32, vd: u32, mod1: u32 },
    /// `SFPADDI`.
    AddI { imm16: u32, vd: u32, mod1: u32 },
    /// `SFPLUT`.
    Lut { vd: u32, mod0: u32 },
    /// `SFPLUTFP32`.
    LutFp32 { vd: u32, mod1: u32 },
    /// `SFPARECIP`.
    Arecip {
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFP_STOCH_RND`.
    Round {
        rounding: u32,
        /// Whether `Imm5` or `UseImm5`, the shift of an integer conversion, is set.
        shifts: bool,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPCAST`.
    Cast { vc: u32, vd: u32, mod1: u32 },
    /// `SFPABS`, of a float or an integer.
    Abs { vc: u32, vd: u32, mod1: u32 },
    /// `SFPSETSGN`.
    SetSign {
        imm1: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPEXEXP`.
    Exponent { vc: u32, vd: u32, mod1: u32 },
    /// `SFPSETEXP`.
    SetExponent {
        imm8: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPDIVP2`.
    ScaleExponent {
        imm8: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPEXMAN`.
    Mantissa { vc: u32, vd: u32, mod1: u32 },
    /// `SFPSETMAN`.
    SetMantissa {
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
}

impl Vector {
    pub(super) fn exec_float(&mut self, site: Site, op: Float) -> Result<(), InterpError> {
        match op {
            Float::Mad {
                va,
                vb,
                vc,
                vd,
                mod1,
            } => {
                if mod1 & 12 != 0 {
                    return Err(
                        site.unmodelled(format!("{} with indirect registers", site.mnemonic))
                    );
                }
                let (a, b, c) = (
                    self.read(site, va)?,
                    self.read(site, vb)?,
                    self.read(site, vc)?,
                );
                let v = std::array::from_fn(|l| {
                    let a = a[l] ^ if mod1 & 1 != 0 { SIGN } else { 0 };
                    let c = c[l] ^ if mod1 & 2 != 0 { SIGN } else { 0 };
                    fma_bh(a, b[l], c)
                });
                self.write(vd, v, false);
            }
            Float::MulI { imm16, vd, mod1 } => {
                let c = self.immediate_operand(site, vd, mod1)?;
                self.write(vd, c.map(|c| fma_bh(imm16 << 16, c, 0)), false);
            }
            Float::AddI { imm16, vd, mod1 } => {
                let c = self.immediate_operand(site, vd, mod1)?;
                let v = c.map(|c| fma_bh(imm16 << 16, 1.0f32.to_bits(), c));
                self.write(vd, v, false);
            }
            Float::Lut { vd, mod0 } => {
                if mod0 & 8 != 0 {
                    return Err(site.unmodelled("SFPLUT with an indirect VD"));
                }
                let l3 = self.read(site, 3)?;
                let t = [
                    self.read(site, 0)?,
                    self.read(site, 1)?,
                    self.read(site, 2)?,
                ];
                let v = std::array::from_fn(|l| lut(t[lut_index(l3[l])][l], l3[l], mod0 & 4 != 0));
                self.write(vd, v, false);
            }
            Float::LutFp32 { vd, mod1 } => self.lut_fp32(site, vd, mod1)?,
            Float::Arecip { vb, vc, vd, mod1 } => {
                if vd >= 8 {
                    return Err(site.unmodelled(format!("SFPARECIP into LReg[{vd}]")));
                }
                if mod1 > arecip_mod1::EXP {
                    return Err(site.reserved(mod1));
                }
                let c = self.read(site, vc)?;
                let b = if mod1 == 1 {
                    self.read(site, vb)?
                } else {
                    [0; 32]
                };
                let d = self.read(site, vd)?;
                let v = std::array::from_fn(|l| arecip(mod1, b[l], c[l], d[l]));
                self.write(vd, v, false);
            }
            Float::Round {
                rounding,
                shifts,
                vc,
                vd,
                mod1,
            } => {
                // Only `Mod1` 4 and 5, which `round` has no model for, read the two.
                if shifts && !matches!(mod1, 4 | 5) {
                    return Err(site.unmodelled(format!(
                        "SFPSTOCHRND with Mod1 {mod1} and Imm5 or UseImm5 (NonContractualBehavior)"
                    )));
                }
                self.round(site, rounding, vc, vd, mod1)?;
            }
            Float::Cast { vc, vd, mod1 } => {
                // Only `SFPCAST_IntFloat` rounding to nearest; the stochastic
                // mode draws on the PRNG, and the other two flavours are other
                // pages (one of them the Tier 2 `IntAbs` bug).
                if mod1 != 0 {
                    return Err(site.unmodelled(format!("SFPCAST with Mod1 {mod1}")));
                }
                let v = self.read(site, vc)?.map(cast_sm32_to_fp32_rne);
                self.write(vd, v, false);
            }
            Float::Abs { vc, vd, mod1 } => {
                let v = self.read(site, vc)?.map(|x| {
                    if x < SIGN {
                        x
                    } else if mod1 & 1 != 0 {
                        // A negative NaN stays as it is.
                        if x > 0xff80_0000 {
                            x
                        } else {
                            x & !SIGN
                        }
                    } else {
                        x.wrapping_neg()
                    }
                });
                self.write(vd, v, false);
            }
            Float::SetSign { imm1, vc, vd, mod1 } => {
                let c = self.read(site, vc)?;
                let sign = self.part(site, mod1, imm1, vd, |b| b >> 31)?;
                let v = std::array::from_fn(|l| (sign[l] << 31) | (c[l] & !SIGN));
                self.write(vd, v, false);
            }
            Float::Exponent { vc, vd, mod1 } => {
                let bias = if mod1 & 1 != 0 { 0 } else { 127 };
                let c = self.read(site, vc)?;
                let v = c.map(|c| (((c >> 23) & 0xff) as i32 - bias) as u32);
                self.write(vd, v, false);
                if vd < 8 {
                    let negative = (mod1 & 2 != 0).then(|| v.map(|v| (v as i32) < 0));
                    self.set_flags(negative, mod1 & 8 != 0);
                }
            }
            Float::SetExponent { imm8, vc, vd, mod1 } => {
                let c = self.read(site, vc)?;
                let from_exponent = mod1 & 2 != 0;
                let e = self.part(site, mod1, imm8, vd, |b| {
                    if from_exponent {
                        (b >> 23) & 0xff
                    } else {
                        b & 0xff
                    }
                })?;
                let v = std::array::from_fn(|l| (c[l] & 0x807f_ffff) | (e[l] << 23));
                self.write(vd, v, false);
            }
            Float::ScaleExponent { imm8, vc, vd, mod1 } => {
                let v = self.read(site, vc)?.map(|c| {
                    let e = match (c >> 23) & 0xff {
                        _ if mod1 & 1 == 0 => imm8,
                        255 => 255,
                        e => (e + imm8) & 0xff,
                    };
                    (c & 0x807f_ffff) | (e << 23)
                });
                self.write(vd, v, false);
            }
            Float::Mantissa { vc, vd, mod1 } => {
                let hidden = if mod1 & 1 != 0 { 0 } else { 1 << 23 };
                let v = self.read(site, vc)?.map(|c| hidden + (c & 0x7f_ffff));
                self.write(vd, v, false);
            }
            Float::SetMantissa {
                imm12,
                vc,
                vd,
                mod1,
            } => {
                let c = self.read(site, vc)?;
                let m = self.part(site, mod1, imm12 << 11, vd, |b| b & 0x7f_ffff)?;
                let v = std::array::from_fn(|l| (c[l] & 0xff80_0000) | m[l]);
                self.write(vd, v, false);
            }
        }
        Ok(())
    }

    /// The part a `SFPSET*` puts in: the immediate where `Mod1` bit 0 says so, else what `of`
    /// takes from each lane of `VD`.
    fn part(
        &self,
        site: Site,
        mod1: u32,
        immediate: u32,
        vd: u32,
        of: impl Fn(u32) -> u32,
    ) -> Result<[u32; 32], InterpError> {
        if mod1 & 1 != 0 {
            return Ok([immediate; 32]);
        }
        Ok(self.read(site, vd)?.map(of))
    }

    /// The register operand of `SFPMULI` and `SFPADDI`: `VD`, negated where `Mod1` says so.
    fn immediate_operand(&self, site: Site, vd: u32, mod1: u32) -> Result<[u32; 32], InterpError> {
        if mod1 & 8 != 0 {
            return Err(site.unmodelled(format!("{} with an indirect VD", site.mnemonic)));
        }
        let c = self.read(site, vd)?;
        Ok(c.map(|c| if mod1 & 2 != 0 { c ^ SIGN } else { c }))
    }

    fn lut_fp32(&mut self, site: Site, vd: u32, mod1: u32) -> Result<(), InterpError> {
        use lutfp32_mod1 as m;
        let fp16_3 = mod1 & m::FP16_3ENTRY_TABLE == m::FP16_3ENTRY_TABLE;
        let indirect = mod1 & m::INDIRECT_VD != 0;
        let mut regs = [[0u32; 32]; 8];
        for (r, reg) in regs.iter_mut().enumerate() {
            let is_read = match r {
                0..=3 => true,
                4..=6 => !fp16_3,
                _ => indirect,
            };
            if is_read {
                *reg = self.read(site, r as u32)?;
            }
        }
        for lane in 0..32 {
            if !self.lane_enabled(lane) {
                continue;
            }
            let lanes = regs.map(|reg| reg[lane]);
            // The Tier 2 hazard, modelled: with `INDIRECT_VD` set --
            // and `FP16_3ENTRY_TABLE` sets it -- the result goes to
            // `LReg[LReg[7] & 15]`, whatever `VD` says.
            let to = if indirect { lanes[7] & 15 } else { vd };
            if to < 8 {
                self.lreg[to as usize].get_or_insert([0; 32])[lane] = lutfp32(mod1, &lanes);
            }
        }
        Ok(())
    }

    /// `SFP_STOCH_RND` of a float to a narrower one.
    fn round(
        &mut self,
        site: Site,
        rounding: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<(), InterpError> {
        let precision = match mod1 {
            0 => Precision::Tf32,
            1 => Precision::Bf16,
            _ => return Err(site.unmodelled("SFPSTOCHRND integer conversion")),
        };
        let rounding = match rounding {
            0 => Rounding::Nearest,
            1 => Rounding::Stochastic,
            2 => Rounding::TowardZero,
            _ => return Err(site.unmodelled("SFPSTOCHRND rounding mode")),
        };
        if rounding == Rounding::Stochastic && self.prng.is_none() {
            return Err(site.unmodelled("unknown PRNG state"));
        }
        let input = self.read(site, vc)?;
        let state = self.prng.unwrap_or([0; 32]);
        let result =
            std::array::from_fn(|l| stochastic::round(input[l], state[l], precision, rounding));
        self.advance_prng();
        self.write(vd, result, false);
        Ok(())
    }
}
