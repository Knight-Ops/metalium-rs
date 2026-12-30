//! Integer arithmetic, shifts and bit operations.

use tt_isa::numerics::sfpu::mul24;

use super::{InterpError, Site, Vector};

/// A bitwise operation of two registers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Logic {
    And,
    Or,
    Xor,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Integer {
    /// `SFPIADD`.
    Add {
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPMUL24`.
    Mul24 {
        va: u32,
        vb: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPSHFT`.
    Shift {
        imm12: u32,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPAND`, `SFPOR` and `SFPXOR`, of registers `a` and `b`.
    Logic { of: Logic, a: u32, b: u32, vd: u32 },
    /// `SFPNOT`.
    Not { vc: u32, vd: u32 },
    /// `SFPLZ`.
    LeadingZeros { vc: u32, vd: u32, mod1: u32 },
}

/// `Imm12`, a signed field.
fn signed12(imm12: u32) -> i32 {
    (imm12 << 20) as i32 >> 20
}

impl Vector {
    pub(super) fn exec_integer(&mut self, site: Site, op: Integer) -> Result<(), InterpError> {
        match op {
            Integer::Add {
                imm12,
                vc,
                vd,
                mod1,
            } => {
                let c = self.read(site, vc)?;
                let b = self.read(site, vd)?;
                let imm = signed12(imm12) as u32;
                let v: [u32; 32] = std::array::from_fn(|l| {
                    if mod1 & 1 != 0 {
                        c[l].wrapping_add(imm)
                    } else if mod1 & 2 != 0 {
                        c[l].wrapping_sub(b[l])
                    } else {
                        c[l].wrapping_add(b[l])
                    }
                });
                self.write(vd, v, false);
                if vd < 8 {
                    let negative = (mod1 & 4 == 0).then(|| v.map(|v| (v as i32) < 0));
                    self.set_flags(negative, mod1 & 8 != 0);
                }
            }
            Integer::Mul24 {
                va,
                vb,
                vc,
                vd,
                mod1,
            } => {
                if mod1 & 12 != 0 {
                    return Err(site.unmodelled("SFPMUL24 with indirect registers"));
                }
                site.no_template_load(vd)?;
                if self.read(site, vc)?.iter().any(|&c| c != 0) {
                    return Err(site.unmodelled(
                        "SFPMUL24 with a non-zero VC (its shift-add is NonContractualBehavior)",
                    ));
                }
                let (a, b) = (self.read(site, va)?, self.read(site, vb)?);
                let v = std::array::from_fn(|l| mul24(a[l], b[l], mod1 & 1 != 0));
                self.write(vd, v, false);
            }
            Integer::Shift {
                imm12,
                vc,
                vd,
                mod1,
            } => {
                if mod1 > 7 || mod1 == 4 || mod1 == 6 {
                    return Err(site.unmodelled(format!("SFPSHFT with reserved Mod1 {mod1}")));
                }
                let c = self.read(site, vc)?;
                let b = self.read(site, vd)?;
                let v = std::array::from_fn(|l| {
                    let mut x = b[l];
                    let mut amount = c[l] as i32;
                    if mod1 & 1 != 0 {
                        if mod1 & 4 != 0 {
                            x = c[l];
                        }
                        amount = signed12(imm12);
                    }
                    let places = amount.unsigned_abs() & 31;
                    if amount >= 0 {
                        x << places
                    } else if mod1 & 2 != 0 {
                        ((x as i32) >> places) as u32
                    } else {
                        x >> places
                    }
                });
                self.write(vd, v, false);
            }
            Integer::Logic { of, a, b, vd } => {
                let (a, b) = (self.read(site, a)?, self.read(site, b)?);
                let v = std::array::from_fn(|l| match of {
                    Logic::And => a[l] & b[l],
                    Logic::Or => a[l] | b[l],
                    Logic::Xor => a[l] ^ b[l],
                });
                self.write(vd, v, false);
            }
            Integer::Not { vc, vd } => {
                let v = self.read(site, vc)?.map(|c| !c);
                self.write(vd, v, false);
            }
            Integer::LeadingZeros { vc, vd, mod1 } => {
                if mod1 & 1 != 0 {
                    return Err(site.unmodelled("SFPLZ with its reserved Mod1 bit"));
                }
                let c = self
                    .read(site, vc)?
                    .map(|c| if mod1 & 4 != 0 { c & 0x7fff_ffff } else { c });
                self.write(vd, c.map(|c| c.leading_zeros()), false);
                if vd < 8 {
                    let nonzero = (mod1 & 2 != 0).then(|| c.map(|c| c != 0));
                    self.set_flags(nonzero, mod1 & 8 != 0);
                }
            }
        }
        Ok(())
    }
}
