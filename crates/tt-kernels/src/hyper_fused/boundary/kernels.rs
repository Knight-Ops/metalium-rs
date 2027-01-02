//! The SFPU kernels of a boundary of a few rows: what each computes, over the rows it has.

use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;

use super::super::{
    ACC_ROW, A_GPR, B_FACE1_GPR, B_GPR, C_GPR, SCALE_STRIDE_GPR, UNPACK_STRIDE_GPR,
};
use crate::code::{Code, LoopedRoles, Programs};
use crate::datapath::{tile_base_units, unpack_datums_to_dst_gpr};
use crate::job::slot;
use crate::memo::KeptPrograms;
use crate::pack_run::PackRun;
use crate::sandwich::sums_of_halves;
use crate::sfpu::kernel::{bias_row, SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::reduce::{self, row_offsets, LayoutKey};
use crate::sfpu::{ops, Format, LReg, LoopPolicy, Program, Scope};
use crate::sfpu_roles::{Role, SfpuRoles};
use crate::tensor::{Result, TensorError};

/// What a unit's kernels are made for: its streams, the tile columns of each it has, and the live rows of
/// a tile.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Span {
    pub(super) streams: usize,
    pub(super) cols: usize,
    pub(super) rows: u32,
    pub(super) sems: SfpuSemaphores,
}

impl Span {
    fn program(&self, body: impl Fn(&mut Program, u32)) -> Code {
        let mut p = Program::over(Scope::rows(self.rows));
        p.for_each_row_group(64, body);
        p.finish_code()
    }

    /// The tiles of a stream after its first.
    fn rest(&self) -> usize {
        self.cols - 1
    }

    fn finish(&self, roles: SfpuRoles, what: &str) -> Result<LoopedRoles> {
        roles.finish(what).map_err(TensorError::Shape)
    }
}

/// `x + w y` of every stream in the place of `x`, and of each stream its tiles' squares added up column by
/// column.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Write {
    pub(super) of: Span,
    /// The streams' tiles, one stream after another.
    pub(super) x: u32,
    pub(super) y: u32,
    /// One tile, a column a stream.
    pub(super) w: u32,
    /// A tile a stream.
    pub(super) squares: u32,
}

impl Write {
    pub(super) fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Write, Programs> = KeptPrograms::new("boundary write programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }

    fn roles(&self) -> Result<LoopedRoles> {
        let (of, stride) = (self.of, tile_base_units(TILE_SLOT));
        let mut roles = SfpuRoles::new(self.x, of.sems);
        roles.unpack.set(UNPACK_STRIDE_GPR, stride);
        roles.unpack.read_from(A_GPR, self.x, stride);
        let next = |unpack: &mut Role| {
            unpack.unpack(A_GPR, Some(UNPACK_STRIDE_GPR), A_ROW);
            unpack.unpack(B_GPR, Some(UNPACK_STRIDE_GPR), B_ROW);
        };
        for s in 0..of.streams {
            roles.unpack.read_from(B_GPR, self.y, stride);
            roles.unpacks(None, |unpack| {
                unpack.unpack_tile(C_GPR, self.w, C_ROW);
                next(unpack);
            });
            roles.unpacks(Some(of.rest()), next);
            // Nothing to unpack: the squares' turn of `Dst`.
            roles.unpacks(None, |_| {});

            roles.computes(None, |math| {
                let mut weight = Program::over(Scope::rows(of.rows));
                weight.broadcast_col(C_ROW, s as u32);
                math.code(&weight.finish_code());
                math.code(&self.tile(true));
            });
            roles.computes(Some(of.rest()), |math| math.code(&self.tile(false)));
            roles.computes(None, |math| math.code(&self.squared()));

            roles.packs_run(PackRun::slots(slot(self.x, s * of.cols), of.cols, OUT_ROW));
            roles.packs_run(PackRun::slots(slot(self.squares, s), 1, OUT_ROW));
        }
        of.finish(roles, "boundary write")
    }

    /// `OUT = A + C B`, squared into the stream's sum, which its `first` tile starts.
    fn tile(&self, first: bool) -> Code {
        self.of.program(|p, o| {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            p.load(LReg::L1, Format::Fp32, B_ROW + o);
            p.load(LReg::L2, Format::Fp32, C_ROW + o);
            p.mad(LReg::L1, LReg::L2, LReg::L0, LReg::L3);
            p.store(LReg::L3, Format::Fp32, OUT_ROW + o);
            if first {
                p.mul(LReg::L3, LReg::L3, LReg::L4);
            } else {
                p.load(LReg::L5, Format::Fp32, ACC_ROW + o);
                p.mad(LReg::L3, LReg::L3, LReg::L5, LReg::L4);
            }
            p.store(LReg::L4, Format::Fp32, ACC_ROW + o);
        })
    }

    fn squared(&self) -> Code {
        self.of.program(|p, o| {
            p.load(LReg::L0, Format::Fp32, ACC_ROW + o);
            p.store(LReg::L0, Format::Fp32, OUT_ROW + o);
        })
    }
}

/// Every stream's tiles times its inverse and the scale's row.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Normalise {
    pub(super) of: Span,
    pub(super) x: u32,
    /// Tiles whose first row is the scale's.
    pub(super) scale: u32,
    /// A tile a stream, each row's inverse in every column.
    pub(super) inverses: u32,
    pub(super) out: u32,
}

impl Normalise {
    pub(super) fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Normalise, Programs> =
            KeptPrograms::new("boundary norm programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }

    fn roles(&self) -> Result<LoopedRoles> {
        let (of, stride) = (self.of, tile_base_units(TILE_SLOT));
        let mut roles = SfpuRoles::new(self.x, of.sems);
        roles.unpack.set(UNPACK_STRIDE_GPR, stride);
        roles.unpack.set(SCALE_STRIDE_GPR, stride);
        roles.unpack.read_from(A_GPR, self.x, stride);
        for (gpr, face) in [(B_GPR, 0), (B_FACE1_GPR, 4 * 256)] {
            roles.unpack.read_from(gpr, self.scale + face, stride);
        }
        let next = |unpack: &mut Role| {
            unpack.unpack(A_GPR, Some(UNPACK_STRIDE_GPR), A_ROW);
            // The scale's one row, of each upper face, four times over.
            for (face, gpr) in [(0, B_GPR), (1, B_FACE1_GPR)] {
                for r in 0..4 {
                    let step = (r == 0).then_some(SCALE_STRIDE_GPR);
                    let row = B_ROW + 4 * face + r;
                    unpack.extend(unpack_datums_to_dst_gpr(gpr, step, 16, row));
                }
            }
        };
        let body = self.tile();
        for s in 0..of.streams {
            roles.unpacks(None, |unpack| {
                unpack.unpack_tile(C_GPR, slot(self.inverses, s), C_ROW);
                next(unpack);
            });
            roles.unpacks(Some(of.rest()), next);
        }
        roles.computes(Some(of.streams * of.cols), |math| math.code(&body));
        let tiles = of.streams * of.cols;
        roles.packs_run(PackRun::slots(self.out, tiles, OUT_ROW));
        of.finish(roles, "boundary norm")
    }

    fn tile(&self) -> Code {
        let mut p = Program::with_policy(LoopPolicy::Unrolled);
        for o in row_offsets(self.of.rows) {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            p.load(LReg::L1, Format::Fp32, C_ROW + o);
            p.load(LReg::L2, Format::Fp32, bias_row(o / 4) + (o & 2));
            p.mul(LReg::L0, LReg::L1, LReg::L3);
            p.mul(LReg::L3, LReg::L2, LReg::L4);
            p.store(LReg::L4, Format::Fp32, OUT_ROW + o);
        }
        p.finish_code()
    }
}

/// The mean over the streams of `sigmoid(logits) xn`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Mix {
    pub(super) of: Span,
    pub(super) logits: u32,
    pub(super) xn: u32,
    pub(super) out: u32,
}

impl Mix {
    pub(super) fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Mix, Programs> = KeptPrograms::new("boundary mix programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }

    fn roles(&self) -> Result<LoopedRoles> {
        let of = self.of;
        let mut roles = SfpuRoles::new(self.logits, of.sems);
        let add = of.program(|p, o| {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            ops::sigmoid_program(p);
            p.load(LReg::L1, Format::Fp32, B_ROW + o);
            p.load(LReg::L2, Format::Fp32, ACC_ROW + o);
            p.mad(LReg::L7, LReg::L1, LReg::L2, LReg::L3);
            p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
        });
        let clear = of.program(|p, o| {
            p.loadi_bits(LReg::L0, 0);
            p.store(LReg::L0, Format::Fp32, ACC_ROW + o);
        });
        let inverse = 1.0 / of.streams as f32;
        let mean = of.program(|p, o| {
            p.load(LReg::L0, Format::Fp32, ACC_ROW + o);
            p.loadi(LReg::L1, inverse);
            p.mul(LReg::L0, LReg::L1, LReg::L2);
            p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        });
        for c in 0..of.cols {
            for s in 0..of.streams {
                let tile = s * of.cols + c;
                roles.unpacks(None, |unpack| {
                    unpack.unpack_tile(A_GPR, slot(self.logits, tile), A_ROW);
                    unpack.unpack_tile(B_GPR, slot(self.xn, tile), B_ROW);
                });
            }
            roles.unpacks(None, |_| {});
            roles.math.code(&clear);
            let (unpacked, free) = (of.sems.unpacked, of.sems.free);
            roles.computes_between([unpacked, free], Some(of.streams), |math| math.code(&add));
            roles.computes(None, |math| math.code(&mean));
        }
        roles.packs_run(PackRun::slots(self.out, of.cols, OUT_ROW));
        of.finish(roles, "boundary mix")
    }
}

/// What a hub makes of its sum over the parts, the streams' mean of it: `m = sum / streams`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Squash {
    /// `silu(m)`.
    Silu,
    /// `2 sigmoid(m)`.
    TwiceSigmoid,
}

impl Squash {
    /// The programs of a hub's sum of `parts` halves of `rows` rows over `layout`.
    pub(super) fn programs(
        self,
        [parts, streams]: [usize; 2],
        rows: u32,
        layout: &reduce::Layout,
    ) -> Programs {
        type Key = (Squash, [usize; 2], u32, LayoutKey);
        static KEPT: KeptPrograms<Key, Programs> = KeptPrograms::new("boundary hub programs");
        let key = (self, [parts, streams], rows, layout.key());
        KEPT.get_or_build(key, layout, |keep, k, layout| {
            let &(squash, [parts, streams], rows, _) = k;
            let end = squash.code(streams, rows);
            keep.programs(reduce::roles_code(
                layout,
                &sums_of_halves(parts, rows),
                &end,
            ))
        })
    }

    fn code(self, streams: usize, rows: u32) -> Vec<Instruction> {
        let inverse = 1.0 / streams as f32;
        let mut p = Program::over(Scope::rows(rows));
        p.for_each_row_group(64, |p, o| {
            p.load(LReg::L1, Format::Fp32, OUT_ROW + o);
            p.loadi(LReg::L2, inverse);
            p.mul(LReg::L1, LReg::L2, LReg::L0);
            ops::sigmoid_program(p);
            match self {
                Squash::Silu => p.mul(LReg::L0, LReg::L7, LReg::L1),
                Squash::TwiceSigmoid => p.add(LReg::L7, LReg::L7, LReg::L1),
            }
            p.store(LReg::L1, Format::Fp32, OUT_ROW + o);
        });
        p.finish_code().expand()
    }
}
