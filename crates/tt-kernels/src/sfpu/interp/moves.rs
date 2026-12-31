//! Values moved unchanged between `Dst`, immediates and `LReg`s, and between lanes.

use tt_isa::sfpu::mod0_fmt::{FP32, INT32};

use super::{InterpError, Site, Vector};

/// A `Dst` access of an `SFPLOAD` or `SFPSTORE`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct DstAccess {
    pub vd: u32,
    pub mod0: u32,
    pub addr_mod: u32,
    pub imm10: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Move {
    /// `SFPLOAD`.
    Load(DstAccess),
    /// `SFPSTORE`.
    Store(DstAccess),
    /// `SFPLOADI`.
    Immediate { vd: u32, mod0: u32, imm16: u32 },
    /// `SFPMOV`.
    Register { vc: u32, vd: u32, mod1: u32 },
    /// `SFPSHFT2`: lanes shifted within each group of eight.
    Lanes { vc: u32, vd: u32, mod1: u32 },
    /// `SFPTRANSP`.
    Transpose,
}

impl Vector {
    pub(super) fn exec_move(&mut self, site: Site, op: Move) -> Result<(), InterpError> {
        match op {
            Move::Load(access) => self.load(site, access),
            Move::Store(access) => self.store(site, access),
            Move::Immediate { vd, mod0, imm16 } => self.load_immediate(site, vd, mod0, imm16),
            Move::Register { vc, vd, mod1 } => self.move_register(site, vc, vd, mod1 & !4),
            Move::Lanes { vc, vd, mod1 } => {
                // `SFPSHFT2_MOD1_SUBVEC_SHFLROR1`, and its zero-filling twin.
                if mod1 != 3 && mod1 != 4 {
                    return Err(site.unmodelled(format!("SFPSHFT2 with Mod1 {mod1}")));
                }
                let c = self.read(site, vc)?;
                let v = std::array::from_fn(|l| {
                    if l & 7 != 0 {
                        c[l - 1]
                    } else if mod1 == 3 {
                        c[l + 7]
                    } else {
                        0
                    }
                });
                self.write(vd, v, false);
                Ok(())
            }
            Move::Transpose => self.transpose(site),
        }
    }

    /// The `Dst` row and column lane `lane` of an `SFPLOAD`/`SFPSTORE` at
    /// `imm10` reaches.
    fn dst_at(&self, imm10: u32, lane: usize) -> (usize, usize) {
        let addr = (imm10 + self.rwc_dst) & 0x3ff;
        let row = (addr & !3) as usize + lane / 8;
        let col = (lane & 7) * 2 + usize::from(addr & 2 != 0);
        (row, col)
    }

    /// Step the `Dst` row counter by address modifier `addr_mod`.
    fn step(&mut self, addr_mod: u32) {
        self.rwc_dst = (self.rwc_dst + self.dst_incr[addr_mod as usize]) & 0x3ff;
    }

    fn load(&mut self, site: Site, access: DstAccess) -> Result<(), InterpError> {
        site.modelled_format(access.mod0)?;
        let v = std::array::from_fn(|l| {
            let (r, c) = self.dst_at(access.imm10, l);
            self.dst[r][c]
        });
        self.write(access.vd, v, false);
        self.step(access.addr_mod);
        Ok(())
    }

    fn store(&mut self, site: Site, access: DstAccess) -> Result<(), InterpError> {
        site.modelled_format(access.mod0)?;
        let vd = access.vd;
        if vd >= 12 {
            return Err(site.unmodelled(format!("SFPSTORE from LReg[{vd}]")));
        }
        let v = self.read(site, vd)?;
        for (l, &x) in v.iter().enumerate() {
            if self.lane_enabled(l) {
                let (r, c) = self.dst_at(access.imm10, l);
                self.dst[r][c] = if access.mod0 == FP32 && x & 0x7f80_0000 == 0 {
                    x & 0x8000_0000
                } else {
                    x
                };
            }
        }
        self.step(access.addr_mod);
        Ok(())
    }

    fn load_immediate(
        &mut self,
        site: Site,
        vd: u32,
        mod0: u32,
        imm: u32,
    ) -> Result<(), InterpError> {
        let old = self.lreg[vd as usize].unwrap_or([0; 32]);
        let v = match mod0 {
            0 => [imm << 16; 32],
            1 => {
                let (s, e, m) = (imm >> 15, (imm >> 10) & 0x1f, imm & 0x3ff);
                [(s << 31) | ((e + 112) << 23) | (m << 13); 32]
            }
            2 => [imm; 32],
            4 => [imm as u16 as i16 as i32 as u32; 32],
            8 => old.map(|x| (imm << 16) | (x & 0xffff)),
            10 => old.map(|x| (x & 0xffff_0000) | imm),
            _ => return Err(site.undefined("SFPLOADI with an undefined Mod0")),
        };
        self.write(vd, v, false);
        Ok(())
    }

    /// `SFPMOV`, `mode` its `Mod1` without the bit the page ignores.
    fn move_register(
        &mut self,
        site: Site,
        vc: u32,
        vd: u32,
        mode: u32,
    ) -> Result<(), InterpError> {
        if mode & 8 != 0 && vc == 9 {
            let old = self
                .prng
                .ok_or_else(|| site.unmodelled("unknown PRNG state"))?;
            self.advance_prng();
            self.write(vd, old, false);
            return Ok(());
        }
        if mode & 8 != 0 {
            return Err(site.unmodelled("SFPMOV from a special register"));
        }
        let x = self.read(site, vc)?;
        let v = x.map(|x| if mode & 1 != 0 { x ^ 0x8000_0000 } else { x });
        self.write(vd, v, mode == 2);
        Ok(())
    }

    fn transpose(&mut self, site: Site) -> Result<(), InterpError> {
        for base in [0usize, 4] {
            let mut r = [[0; 32]; 4];
            for (i, ri) in r.iter_mut().enumerate() {
                *ri = self.read(site, (base + i) as u32)?;
            }
            let old = r;
            for col in 0..8 {
                for i in 0..4 {
                    for j in 0..i {
                        let (ij, ji) = (old[i][j * 8 + col], old[j][i * 8 + col]);
                        if self.lane_enabled(j * 8 + col) {
                            r[i][j * 8 + col] = ji;
                        }
                        if self.lane_enabled(i * 8 + col) {
                            r[j][i * 8 + col] = ij;
                        }
                    }
                }
            }
            for (i, ri) in r.iter().enumerate() {
                self.lreg[base + i] = Some(*ri);
            }
        }
        Ok(())
    }
}

impl Site {
    /// Refuse a `Dst` format but the two with a model: FP32, `Dst32b` as it is on a load, its
    /// denormals flushed on a store (`ToFP32`), and INT32, the 32 bits as they are either way.
    fn modelled_format(self, mod0: u32) -> Result<(), InterpError> {
        if mod0 != FP32 && mod0 != INT32 {
            return Err(self.unmodelled(format!("{} with Mod0 {mod0}", self.mnemonic)));
        }
        Ok(())
    }
}
