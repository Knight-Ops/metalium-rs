//! The configuration a program writes: constant registers, address modifiers, the `Dst` counter.

use super::{InterpError, Site, Vector};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Config {
    /// `SFPCONFIG`.
    Constant { imm16: u32, vd: u32, mod1: u32 },
    /// `SETC16`.
    AddrMod { index: u32, value: u32 },
    /// `SETRWC`: whether it clears `Dst`'s counter, and whether it does anything else.
    Counters { clears_dst: bool, other: bool },
}

impl Vector {
    pub(super) fn exec_config(&mut self, site: Site, op: Config) -> Result<(), InterpError> {
        match op {
            Config::Constant { imm16, vd, mod1 } => self.write_constant(site, imm16, vd, mod1),
            Config::AddrMod { index, value } => {
                // An address modifier's `Dst` increment, and only that: the
                // field's word is written whole, and anything else in it set
                // would be a mode this model does not have.
                let entry = (0..8).find(|&e| {
                    u32::from(crate::datapath::addr_mod_entry(e).dst_incr.addr32()) == index
                });
                match entry {
                    Some(e) if value & !0x3ff == 0 => self.dst_incr[e] = value,
                    Some(_) => {
                        return Err(
                            site.unmodelled("an address modifier's CR, clear or fidelity bits")
                        )
                    }
                    None => {
                        return Err(site.unmodelled(format!("SETC16 of ThreadConfig entry {index}")))
                    }
                }
                Ok(())
            }
            Config::Counters { clears_dst, other } => {
                // Only the counter-clearing form the builder emits.
                if other {
                    return Err(site.unmodelled("SETRWC other than clearing Dst"));
                }
                if clears_dst {
                    self.rwc_dst = 0;
                }
                Ok(())
            }
        }
    }

    /// `SFPCONFIG` of `LReg[11..15]`, the only targets modelled: the `SFPLOADMACRO` templates,
    /// `Misc` and `LaneConfig` are not.
    fn write_constant(
        &mut self,
        site: Site,
        imm16: u32,
        vd: u32,
        mod1: u32,
    ) -> Result<(), InterpError> {
        if !(11..15).contains(&vd) {
            return Err(site.unmodelled(format!("SFPCONFIG of target {vd}")));
        }
        let fixed = [0xbf80_0000u32, 0x3b00_0000, 0xbf2c_c4c7, 0xbeb0_8ff9];
        let src = if mod1 & 1 != 0 {
            [fixed[vd as usize - 11]; 32]
        } else {
            self.read(site, 0)?
        };
        let mut r = self.lreg[vd as usize].unwrap_or([0; 32]);
        let mut all = true;
        for (l, x) in r.iter_mut().enumerate() {
            // Both the lane mask and the predication are lane `l & 7`'s.
            let masked = mod1 & 8 != 0 && imm16 >> ((l & 7) * 2) & 1 == 0;
            if masked || !self.lane_enabled(l & 7) {
                all = false;
                continue;
            }
            *x = src[l & 7];
        }
        if !all && self.lreg[vd as usize].is_none() {
            return Err(site.unmodelled(format!(
                "SFPCONFIG writing some lanes of LReg[{vd}], which holds nothing established"
            )));
        }
        self.lreg[vd as usize] = Some(r);
        Ok(())
    }
}
