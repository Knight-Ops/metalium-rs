//! The kernels of the grouped norm: the sum of squares, then the scale.

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use super::{
    ACC_ROW, A_GPR, B_FACE1_GPR, B_GPR, C_GPR, OUT_GPR, PACK_STRIDE_GPR, UNPACK_STRIDE_GPR,
};
use crate::code::{LoopedRoles, Programs};
use crate::datapath::{pack_dest_units, tile_base_units, unpack_datums_to_dst_gpr};
use crate::memo::{KeptPrograms, Scalar};
use crate::sfpu::kernel::{bias_row, SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::op_kind::BinaryOp;
use crate::sfpu::reduce::{self, Axis, ReduceOp};
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};
use crate::sfpu_roles::{Role, SfpuRoles};
use crate::tensor::{Result, TensorError};

/// Phase 0 math for one tile: `x_next = A + B * C` stored at `OUT_ROW`, and `sum_sq` accumulated
/// into `ACC_ROW` in exact tile order (`first` overwrites `ACC_ROW`, later tiles add).
pub(crate) fn write_sum_sq_math(first: bool, skip_w: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        if !skip_w {
            p.load(LReg::L2, Format::Fp32, C_ROW + o);
            p.mul(LReg::L1, LReg::L2, LReg::L1);
        }
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        p.mul(LReg::L2, LReg::L2, LReg::L3);
        if first {
            p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
        } else {
            p.load(LReg::L4, Format::Fp32, ACC_ROW + o);
            p.add(LReg::L4, LReg::L3, LReg::L4);
            p.store(LReg::L4, Format::Fp32, ACC_ROW + o);
        }
    });
    p.finish_code()
}

/// Phase 0 final reduction: copies `ACC_ROW` to `OUT_ROW`, folds across columns, and computes
/// `sqrt(sum / h_cols + eps)` in exact `rms_norm_grouped` order.
pub(crate) fn finish_rms_math(h_cols: usize, eps: f32, live_rows: u32) -> crate::code::Code {
    let mut cp = Program::new();
    cp.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, ACC_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    let mut ins = cp.finish_code().expand();
    ins.extend(reduce::finish_rows(ReduceOp::Sum, Axis::Cols, live_rows));
    ins.extend(norm::statistic_of(
        h_cols,
        Statistic::Rms { eps },
        live_rows,
    ));
    crate::code::Code::plain(ins)
}

/// Phase 1 math for one tile: `OUT = (A / C) * row_broadcast(B)`, matching
/// `ops::code_for(DIV, Broadcast::Col)` followed by `ops::code_for(MUL, Broadcast::Row)` bit for bit.
pub(crate) fn norm_scale_math(skip_scale: bool) -> crate::code::Code {
    let mut div_p = Program::new();
    sfpu::ops::binary_constants(&mut div_p, BinaryOp::Div, [0.0; 2]);
    div_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, C_ROW + o);
        sfpu::ops::scale_large_divisor(p, LReg::L0, LReg::L1, LReg::L3, LReg::L4);
        p.recip(LReg::L1, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        sfpu::ops::divide(
            p,
            LReg::L0,
            LReg::L1,
            LReg::L2,
            LReg::L5,
            LReg::L3,
            LReg::L4,
            LReg::L7,
        );
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
    });
    let code = div_p.finish_code();
    if skip_scale {
        return code;
    }
    let mut mul_p = Program::with_policy(LoopPolicy::Unrolled);
    mul_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, OUT_ROW + o);
        p.load(LReg::L1, Format::Fp32, bias_row(o / 4) + (o & 2));
        p.mul(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    code.then(mul_p.finish_code())
}

/// The residual write a Phase 0 strip makes before it sums: `y`'s tiles, the weights' tile and the
/// weight column (the stream).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Inject {
    pub(super) y_at: u64,
    pub(super) w_at: u64,
    pub(super) stream: u32,
}

/// Phase 0 math for one tile of a norm alone (no [`Inject`]): `A`'s squares accumulated into
/// `ACC_ROW` as [`write_sum_sq_math`] accumulates `x_next`'s.
pub(crate) fn sum_sq_math(first: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L2, Format::Fp32, A_ROW + o);
        p.mul(LReg::L2, LReg::L2, LReg::L3);
        if !first {
            p.load(LReg::L4, Format::Fp32, ACC_ROW + o);
            p.add(LReg::L4, LReg::L3, LReg::L3);
        }
        p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
    });
    p.finish_code()
}

/// What decides the programs of a Phase 0 strip: `cols` tiles at `x_at`, the row's sum started where
/// `first` and the statistic made from it where `finalize`. With `inject` the strip's tiles are
/// `x + w y`, packed back where `x` lay; without, `x`'s own, and only the statistic is packed.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(super) struct Phase0 {
    pub(super) x_at: u64,
    pub(super) inject: Option<Inject>,
    pub(super) stat_at: u64,
    pub(super) cols: usize,
    pub(super) first: bool,
    /// The last strip of a row: its statistic's columns, epsilon and live rows.
    pub(super) finalize: Option<(usize, Scalar, u32)>,
    pub(super) sems: SfpuSemaphores,
    pub(super) skip_w: bool,
}

impl Phase0 {
    /// The strip whose programs this one's are: only a row's first lays the weights' column out.
    pub(super) fn key(self) -> Self {
        let inject = self.inject.map(|i| Inject {
            stream: if self.first { i.stream } else { 0 },
            ..i
        });
        Phase0 { inject, ..self }
    }

    pub(super) fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Phase0, Programs> =
            KeptPrograms::new("streamed norm sum programs");
        KEPT.get_or_try_build(self.key(), (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }

    fn roles(&self) -> Result<LoopedRoles> {
        let sems = self.sems;
        // What a tile's sum ends in: its result to pack, or `Dst` free again (nothing to pack).
        let summed = match self.inject {
            Some(_) => sems.computed,
            None => sems.free,
        };
        // The strip's tiles after its first, which brings the weights' with it where the row's.
        let rest = Some(self.cols - 1);
        let stride = tile_base_units(TILE_SLOT);
        let mut roles = SfpuRoles::new(self.x_at, sems);

        roles.unpack.set(UNPACK_STRIDE_GPR, stride);
        roles.unpack.read_from(A_GPR, self.x_at, stride);
        if let Some(i) = &self.inject {
            roles.unpack.read_from(B_GPR, i.y_at, stride);
            roles.unpack.read_at(C_GPR, i.w_at);
        }
        let next = |unpack: &mut Role| {
            unpack.unpack(A_GPR, Some(UNPACK_STRIDE_GPR), A_ROW);
            if self.inject.is_some() {
                unpack.unpack(B_GPR, Some(UNPACK_STRIDE_GPR), B_ROW);
            }
        };
        roles.unpacks(None, |unpack| {
            if self.first && self.inject.is_some() {
                unpack.unpack(C_GPR, None, C_ROW);
            }
            next(unpack);
        });
        roles.unpacks(rest, next);

        roles.computes_between([sems.unpacked, summed], None, |math| {
            if let (true, Some(i)) = (self.first, &self.inject) {
                let mut bp = Program::with_policy(LoopPolicy::Unrolled);
                bp.broadcast_col(C_ROW, i.stream);
                math.extend(bp.finish());
            }
            math.code(&self.sum(self.first));
        });
        roles.computes_between([sems.unpacked, summed], rest, |math| {
            math.code(&self.sum(false));
        });
        if let Some((h_cols, eps, live_rows)) = self.finalize {
            roles.computes_between([sems.free, sems.computed], None, |math| {
                math.code(&finish_rms_math(h_cols, eps.get(), live_rows));
            });
        }

        if self.inject.is_some() {
            roles.pack.set(PACK_STRIDE_GPR, stride);
            roles.pack.write_from(OUT_GPR, self.x_at, stride);
            roles.packs(Some(self.cols), |pack| {
                pack.pack(OUT_GPR, Some(PACK_STRIDE_GPR), OUT_ROW, L1Format::Fp32);
            });
        }
        if self.finalize.is_some() {
            roles
                .pack
                .set(OUT_GPR, pack_dest_units(self.stat_at + TILE_DATA));
            roles.packs(None, |pack| {
                pack.pack(OUT_GPR, None, OUT_ROW, L1Format::Fp32);
            });
        }
        roles
            .finish("hyper_write_norm p0")
            .map_err(TensorError::Shape)
    }

    /// One tile's part of the row's sum of squares, which the row's first tile starts.
    fn sum(&self, starts: bool) -> crate::code::Code {
        match self.inject {
            Some(_) => write_sum_sq_math(starts, self.skip_w),
            None => sum_sq_math(starts),
        }
    }
}

/// What decides the programs of a Phase 1 strip:
/// `(x / broadcast_col0(stat)) * row_broadcast(scale)` into `out`.
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub(super) struct Phase1 {
    /// Where the strip, the scale, the statistic and the result lie.
    pub(super) at: [u64; 4],
    pub(super) cols: usize,
    pub(super) sems: SfpuSemaphores,
    pub(super) skip_scale: bool,
}

impl Phase1 {
    pub(super) fn programs(self) -> Result<Programs> {
        static KEPT: KeptPrograms<Phase1, Programs> =
            KeptPrograms::new("streamed norm scale programs");
        KEPT.get_or_try_build(self, (), |keep, k, ()| Ok(keep.programs(k.roles()?)))
    }

    fn roles(&self) -> Result<LoopedRoles> {
        let [x_at, scale_at, stat_at, out_at] = self.at;
        // The tiles after the first, which brings the statistic's with it.
        let rest = Some(self.cols - 1);
        let stride = tile_base_units(TILE_SLOT);
        let mut roles = SfpuRoles::new(x_at, self.sems);

        roles.unpack.set(UNPACK_STRIDE_GPR, stride);
        roles.unpack.read_from(A_GPR, x_at, stride);
        roles.unpack.read_from(B_GPR, scale_at, stride);
        roles
            .unpack
            .read_from(B_FACE1_GPR, scale_at + 4 * 256, stride);
        roles.unpack.read_at(C_GPR, stat_at);
        let next = |unpack: &mut Role| {
            unpack.unpack(A_GPR, Some(UNPACK_STRIDE_GPR), A_ROW);
            // The scale's one row, of each upper face, four times over.
            for (face, gpr) in [(0, B_GPR), (1, B_FACE1_GPR)] {
                for r in 0..4 {
                    let step = (r == 0).then_some(UNPACK_STRIDE_GPR);
                    let row = B_ROW + 4 * face + r;
                    unpack.extend(unpack_datums_to_dst_gpr(gpr, step, 16, row));
                }
            }
        };
        roles.unpacks(None, |unpack| {
            unpack.unpack(C_GPR, None, C_ROW);
            next(unpack);
        });
        roles.unpacks(rest, next);

        let body = norm_scale_math(self.skip_scale);
        roles.computes(None, |math| {
            let mut bp = Program::with_policy(LoopPolicy::Unrolled);
            bp.broadcast_col0(C_ROW);
            math.extend(bp.finish());
            math.code(&body);
        });
        roles.computes(rest, |math| math.code(&body));

        roles.pack.set(PACK_STRIDE_GPR, stride);
        roles.pack.write_from(OUT_GPR, out_at, stride);
        roles.packs(Some(self.cols), |pack| {
            pack.pack(OUT_GPR, Some(PACK_STRIDE_GPR), OUT_ROW, L1Format::Fp32);
        });
        roles
            .finish("hyper_write_norm p1")
            .map_err(TensorError::Shape)
    }
}
