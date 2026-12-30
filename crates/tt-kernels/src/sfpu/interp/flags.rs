//! Comparisons, and the lane flags and their stack.

use tt_isa::numerics::sfpu::sign_mag_is_smaller;

use super::{InterpError, Site, Vector};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Flags {
    /// `SFPSETCC`.
    Set { imm1: u32, vc: u32, mod1: u32 },
    /// `SFPGT` (`greater`, `VD > VC`) and `SFPLE` (`VD <= VC`).
    Compare {
        greater: bool,
        vc: u32,
        vd: u32,
        mod1: u32,
    },
    /// `SFPSWAP`: which of two registers holds the smaller value, lane by lane.
    Swap { vc: u32, vd: u32, mod1: u32 },
    /// `SFPENCC`.
    Enable { imm2: u32, mod1: u32 },
    /// `SFPPUSHC`.
    Push { mod1: u32 },
    /// `SFPPOPC`.
    Pop { mod1: u32 },
    /// `SFPCOMPC`.
    Complement,
}

impl Vector {
    pub(super) fn exec_flags(&mut self, site: Site, op: Flags) -> Result<(), InterpError> {
        match op {
            Flags::Set { imm1, vc, mod1 } => {
                let c = self.read(site, vc)?;
                for l in 0..32 {
                    if !self.lane_enabled(l) {
                        continue;
                    }
                    self.lane_flags[l] = if !self.use_flags[l] || mod1 & 8 != 0 {
                        false
                    } else if mod1 & 1 != 0 {
                        imm1 != 0
                    } else {
                        let c = c[l] as i32;
                        match mod1 {
                            0 => c < 0,
                            2 => c != 0,
                            4 => c >= 0,
                            6 => c == 0,
                            _ => return Err(site.undefined("SFPSETCC with an undefined Mod1")),
                        }
                    };
                }
            }
            Flags::Compare {
                greater,
                vc,
                vd,
                mod1,
            } => {
                if mod1 & 2 != 0 {
                    return Err(
                        site.unmodelled(format!("{} mutating the flag stack", site.mnemonic))
                    );
                }
                site.no_template_load(vd)?;
                let (c, d) = (self.read(site, vc)?, self.read(site, vd)?);
                let holds: [bool; 32] =
                    std::array::from_fn(|l| sign_mag_is_smaller(c[l], d[l]) == greater);
                if mod1 & 8 != 0 {
                    self.write(vd, holds.map(|s| if s { u32::MAX } else { 0 }), false);
                }
                if mod1 & 1 != 0 {
                    self.set_flags(Some(holds), false);
                }
            }
            Flags::Swap { vc, vd, mod1 } => self.swap(site, vc, vd, mod1)?,
            Flags::Enable { imm2, mod1 } => {
                for l in 0..32 {
                    if mod1 & 2 != 0 {
                        self.use_flags[l] = imm2 & 1 != 0;
                    } else if mod1 & 1 != 0 {
                        self.use_flags[l] = !self.use_flags[l];
                    }
                    self.lane_flags[l] = if mod1 & 8 != 0 { imm2 & 2 != 0 } else { true };
                }
            }
            Flags::Push { mod1 } => {
                if mod1 != 0 {
                    return Err(site.unmodelled(format!("SFPPUSHC with Mod1 {mod1}")));
                }
                for l in 0..32 {
                    if self.stack[l].len() >= 8 {
                        return Err(site.undefined("SFPPUSHC on a full flag stack"));
                    }
                    self.stack[l].push((self.lane_flags[l], self.use_flags[l]));
                }
            }
            Flags::Pop { mod1 } => {
                if mod1 != 0 {
                    return Err(site.unmodelled(format!("SFPPOPC with Mod1 {mod1}")));
                }
                for l in 0..32 {
                    let (f, u) = self.stack[l]
                        .pop()
                        .ok_or_else(|| site.undefined("SFPPOPC on an empty flag stack"))?;
                    self.lane_flags[l] = f;
                    self.use_flags[l] = u;
                }
            }
            Flags::Complement => {
                for l in 0..32 {
                    let (tf, tu) = self.stack[l].last().copied().unwrap_or((true, true));
                    self.lane_flags[l] = tu && self.use_flags[l] && tf && !self.lane_flags[l];
                }
            }
        }
        Ok(())
    }

    /// The flags of the enabled lanes: `to` where an instruction sets them, then inverted where it
    /// asks for that.
    pub(super) fn set_flags(&mut self, to: Option<[bool; 32]>, invert: bool) {
        for l in 0..32 {
            if self.lane_enabled(l) {
                let flag = to.map_or(self.lane_flags[l], |to| to[l]);
                self.lane_flags[l] = flag != invert;
            }
        }
    }

    fn swap(&mut self, site: Site, vc: u32, vd: u32, mod1: u32) -> Result<(), InterpError> {
        site.no_template_load(vd)?;
        // `VDGetsMin`, one bit a lane; `LaneConfig` is zero here, so
        // neither `EXCHANGE_SRCB_SRCC` nor `ENABLE_DEST_INDEX` applies.
        let gets_min: u32 = match mod1 {
            1 => 0xffff_ffff,
            2 => 0x0000_ffff,
            3 => 0x00ff_00ff,
            4 => 0xff00_00ff,
            5 => 0x0000_00ff,
            6 => 0x0000_ff00,
            7 => 0x00ff_0000,
            8 => 0xff00_0000,
            0 | 9 => 0,
            _ => {
                return Err(
                    site.unmodelled(format!("SFPSWAP with Mod1 {mod1} (NonContractualBehavior)"))
                )
            }
        };
        let (c, d) = (self.read(site, vc)?, self.read(site, vd)?);
        let (mut nc, mut nd) = (c, d);
        for l in 0..32 {
            if !self.lane_enabled(l) {
                continue;
            }
            let swap = mod1 == 0 || {
                let s =
                    sign_mag_is_smaller(c[l], d[l]) || (c[l] == d[l] && c[l] & 0x8000_0000 != 0);
                s == (gets_min >> l & 1 != 0)
            };
            if swap {
                nc[l] = d[l];
                nd[l] = c[l];
            }
        }
        if vc < 8 {
            self.lreg[vc as usize] = Some(nc);
        }
        if vd < 8 {
            self.lreg[vd as usize] = Some(nd);
        }
        Ok(())
    }
}
