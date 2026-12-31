//! Opt-in matrix-unit elementwise arithmetic with reduced Src precision.
use crate::{
    code::Programs,
    datapath::{self, Unpacker, UNPACK},
    emit,
    matmul::Fidelity,
    memo::KeptPrograms,
    sfpu::kernel,
    tensor::{DramAlloc, DramTensor, Elem, Pad, Placement, Result, Step, TensorError, Work},
};
use tt_isa::dm::words;
use tt_isa::{
    backend::{thread_entry, Before, ConfigWords},
    cfg::generated::{alu, thread},
    constant,
    dm::record,
    isa::{
        generated::typed::{Elwadd, Elwmul, Elwsub, Movd2A, Movd2B, Setrwc},
        Bits, Instruction,
    },
    matrix::{Banks, Empty, Loaded},
    sync::{self, Unit},
};
pub use tt_isa::{matrix::SrcBroadcast, numerics::MatrixEltwiseOp};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SrcPrecision {
    Tf32,
    Bf16,
}
impl SrcPrecision {
    pub const fn code(self) -> u32 {
        match self {
            Self::Tf32 => 4,
            Self::Bf16 => 5,
        }
    }
}

/// Second stage of a resident matrix chain. Dst-to-Src conversion truncates
/// the intermediate to TF32 (10 fraction bits) or BF16 (7 fraction bits).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MatrixChainTail {
    /// `op(Q(first(a, b)), b)`.
    WithRhs(MatrixEltwiseOp),
    /// `op(a, Q(first(a, b)))`.
    WithLhs(MatrixEltwiseOp),
    /// `Q(first(a, b)) * Q(first(a, b))`.
    Square,
}

/// Immutable engine selection. SFPU preserves the existing numerical contract.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ElementwiseMode {
    #[default]
    Sfpu,
    Matrix {
        precision: SrcPrecision,
        fidelity: Fidelity,
    },
}

pub(crate) fn broadcast(a: [usize; 2], b: [usize; 2]) -> Result<SrcBroadcast> {
    if a == b {
        Ok(SrcBroadcast::None)
    } else if b == [1, 1] {
        Ok(SrcBroadcast::Scalar)
    } else if b == [1, a[1]] {
        Ok(SrcBroadcast::Row)
    } else if b == [a[0], 1] {
        Ok(SrcBroadcast::Column)
    } else {
        Err(TensorError::Shape(format!("matrix elementwise requires equal shapes or RHS row/column/scalar broadcast: {a:?}, {b:?}")))
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Config {
    pub packed: bool,
    pub simulated: bool,
    pub precision: SrcPrecision,
    pub fidelity: Fidelity,
    pub op: MatrixEltwiseOp,
    pub broadcast: SrcBroadcast,
    pub tail: Option<MatrixChainTail>,
}

/// The programs of a tile, one for every tile of an op ([`roles`]).
fn programs(config: Config) -> Programs {
    static KEPT: KeptPrograms<Config, Programs> = KeptPrograms::new("matrix element-wise programs");
    KEPT.get_or_build(config, (), |keep, &config, ()| keep.plain(roles(config)))
}

/// One physical tile, four face unpacks and eight aligned 8×16 consumers.
/// All state is established per invocation; each bank is released once per
/// face, leaving bank pointers in lockstep. Multiplication starts with clear Dst.
fn roles(config: Config) -> [Vec<Instruction>; 3] {
    let layout = kernel::plan_layout(1, kernel::Operands::Binary)
        .expect("one tile of a binary op fits an empty arena");
    let sems = layout.sems;
    let mut up = datapath::src_thread_config();
    up.extend(sync::take(sems.free, Before::UNPACKER));
    let mut math = config.math_setup();
    let mut empty = Banks::after_reset();
    for face in 0..4 {
        let banks = config.unpack_face(&mut up, empty, &layout, face);
        up.push(emit::wait_for_unpacker0(Before::EVERYTHING));
        up.extend(sync::post_after(Unit::Unpacker1, sems.unpacked));
        math.extend(sync::take(sems.unpacked, Before::MATRIX));
        empty = match config.tail {
            Some(tail) => config.chain_face(&mut math, banks, tail, face),
            None => config.face(&mut math, banks, face),
        };
    }
    if config.tail.is_some() {
        math.extend(IMPLIED_FORMATS);
        let mut defaults = ConfigWords::new();
        emit::built(defaults.set_all(&[
            (alu::ALU_FORMAT_SPEC_REG_SrcA_override, 0),
            (alu::ALU_FORMAT_SPEC_REG_SrcB_override, 0),
        ]));
        math.extend(datapath::config_program(&defaults));
    }
    math.extend(sync::post_after(Unit::Matrix, sems.computed));
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(datapath::pack_tile_from_dst(
        layout.out_at + tt_isa::dm::TILE_DATA,
        0,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    [up, math, pack]
}

/// The math role takes `Src`'s formats from the configuration, where a chain names them as it moves
/// `Dst` back to `Src`.
const NAMED_FORMATS: [Instruction; 2] = [
    constant!(thread_entry(&[(thread::DISABLE_IMPLIED_SRCA_FMT_Base, 1)])),
    constant!(thread_entry(&[(thread::DISABLE_IMPLIED_SRCB_FMT_Base, 1)])),
];

/// It takes them from the unpackers again, as ordinary kernels expect. Source ownership is already
/// released by then, and DVALID and the bank pointers stay as they are.
const IMPLIED_FORMATS: [Instruction; 2] = [
    constant!(thread_entry(&[(thread::DISABLE_IMPLIED_SRCA_FMT_Base, 0)])),
    constant!(thread_entry(&[(thread::DISABLE_IMPLIED_SRCB_FMT_Base, 0)])),
];

type BothLoaded = Banks<Loaded, Loaded>;

impl Config {
    /// The math role up to its first face.
    fn math_setup(&self) -> Vec<Instruction> {
        // Word 7 also holds both CLR_DVALID disable bits: writing it whole
        // establishes release behavior as well as the math Dst offset.
        let mut math = vec![
            datapath::state_id(),
            datapath::thread_entry(thread::DEST_TARGET_REG_CFG_MATH_Offset, 0),
        ];
        let mut words = ConfigWords::new();
        // ttsim refuses this register even at zero (divergence row 21)
        // and implicitly models the reset base. Silicon must write it.
        if !self.simulated {
            emit::built(words.set(alu::DEST_REGW_BASE_Base, 0));
        }
        emit::built(words.set_all(&[
            (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
            (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0),
        ]));
        if self.tail.is_some() {
            math.extend(NAMED_FORMATS);
            let format = self.precision.code();
            emit::built(words.set_all(&[
                (alu::ALU_FORMAT_SPEC_REG_SrcA_override, 1),
                (alu::ALU_FORMAT_SPEC_REG_SrcA_val, format),
                (alu::ALU_FORMAT_SPEC_REG_SrcB_override, 1),
                (alu::ALU_FORMAT_SPEC_REG_SrcB_val, format),
            ]));
        }
        math.extend(datapath::config_program(&words));
        math.extend(crate::matmul::math_prelude());
        math
    }

    /// Face `face` of both operands into `Src`, `B`'s the one that is broadcast over it.
    fn unpack_face(
        &self,
        up: &mut Vec<Instruction>,
        empty: Banks<Empty, Empty>,
        layout: &kernel::Layout,
        face: u64,
    ) -> BothLoaded {
        up.extend(datapath::clear_unpackers_adcs());
        let b_face = match self.broadcast {
            SrcBroadcast::None => face,
            SrcBroadcast::Row => face % 2,
            SrcBroadcast::Column => face / 2 * 2,
            SrcBroadcast::Scalar => 0,
        };
        let b_at = layout.b_at.expect("a binary op has a second operand");
        let (bytes, l1_format) = if self.packed { (2, 5) } else { (4, 0) };
        let mut words = ConfigWords::new();
        for (unpacker, base, source_face) in [
            (Unpacker::SrcA, layout.a_at, face),
            (Unpacker::SrcB, b_at, b_face),
        ] {
            datapath::unpack_src_config(
                &mut words,
                unpacker,
                datapath::flat_descriptor(256).with_in_data_format_raw(l1_format),
                base + source_face * 256 * bytes,
                self.precision.code(),
            );
        }
        emit::built(words.set_all(&[
            (alu::ALU_ACC_CTRL_Fp32_enabled, 1),
            (alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0),
        ]));
        up.extend(datapath::config_program(&words));
        up.push(datapath::set_adc_x(Unpacker::SrcA, 0, 255));
        up.push(datapath::set_adc_x(Unpacker::SrcB, 0, 255));
        let (a, banks) = empty.unpack_a(UNPACK);
        let (b, banks) = banks.unpack_b(UNPACK);
        up.extend([a, b]);
        banks
    }

    /// The passes over a half that `op` takes: a product's fidelity phases, one of a sum.
    fn phases(&self, op: MatrixEltwiseOp) -> u32 {
        match op {
            MatrixEltwiseOp::Mul => self.fidelity.phases(),
            MatrixEltwiseOp::Add | MatrixEltwiseOp::Sub => 1,
        }
    }

    /// `op` of a face, handing both banks back with its last instruction.
    fn face(
        &self,
        math: &mut Vec<Instruction>,
        mut banks: BothLoaded,
        face: u64,
    ) -> Banks<Empty, Empty> {
        for half in 0..2 {
            let b_half = if self.broadcast.row() { 0 } else { half };
            math.push(half_rwc(half, b_half));
            // The last consumer below releases both banks exactly once.
            for _ in 0..self.phases(self.op) - half {
                banks = eltwise(math, banks, self.op, half_row(face, half), self.broadcast);
            }
        }
        let dst_row = half_row(face, 1);
        let (i, empty) = match self.op {
            MatrixEltwiseOp::Add => {
                let add = Elwadd {
                    dst_row,
                    ..Elwadd::ZERO
                };
                banks.elwadd_release_both(add, self.broadcast)
            }
            MatrixEltwiseOp::Sub => {
                let sub = Elwsub {
                    dst_row,
                    ..Elwsub::ZERO
                };
                banks.elwsub_release_both(sub, self.broadcast)
            }
            MatrixEltwiseOp::Mul => banks.elwmul_release_both(mul(dst_row), self.broadcast),
        };
        math.push(i);
        empty
    }

    /// `op` of a face, taken back into `Src` as `tail` says, and `tail`'s op of that.
    fn chain_face(
        &self,
        math: &mut Vec<Instruction>,
        mut banks: BothLoaded,
        tail: MatrixChainTail,
        face: u64,
    ) -> Banks<Empty, Empty> {
        let stage = |math: &mut Vec<Instruction>, mut banks, op, half| {
            math.push(half_rwc(half, half));
            for _ in 0..self.phases(op) {
                banks = eltwise(math, banks, op, half_row(face, half), SrcBroadcast::None);
            }
            banks
        };
        for half in 0..2 {
            banks = stage(math, banks, self.op, half);
            let dst = half_row(face, half).get();
            for row in [0, 4] {
                let (src_row, dst_row) = (emit::src_row(row), emit::dst_row(dst + row));
                let (i, next) = match tail {
                    MatrixChainTail::WithRhs(_) => banks.movd2a(Movd2A {
                        move4_rows: Bits::ONE,
                        src_row,
                        dst_row,
                        ..Movd2A::ZERO
                    }),
                    MatrixChainTail::WithLhs(_) | MatrixChainTail::Square => banks.movd2b(Movd2B {
                        move4_rows: Bits::ONE,
                        src_row,
                        dst_row,
                        ..Movd2B::ZERO
                    }),
                };
                math.push(i);
                banks = next;
            }
            if tail == MatrixChainTail::Square {
                for row in [Bits::ZERO, Bits::of::<4>()] {
                    let (i, next) = banks.movb2a(row, Bits::ZERO, true, row);
                    math.push(i);
                    banks = next;
                }
            }
            // Only this half is cleared: earlier final rows stay live
            // until the packer consumes the entire tile.
            // Sixteen physical rows are eight FP32 rows. Avoid
            // one-row ZEROACC's silicon physical-address behavior
            // (divergence 51) while preserving earlier final halves.
            math.push(datapath::clear_dst_block(dst / 8));
            let second = match tail {
                MatrixChainTail::WithRhs(op) | MatrixChainTail::WithLhs(op) => op,
                MatrixChainTail::Square => MatrixEltwiseOp::Mul,
            };
            banks = stage(math, banks, second, half);
        }
        let (a, banks) = banks.release_a();
        let (b, empty) = banks.release_b();
        math.extend([a, b]);
        empty
    }
}

/// The first `Dst` row of half `half` of face `face`.
fn half_row(face: u64, half: u32) -> Bits<10> {
    emit::dst_row(face as u32 * 16 + half * 8)
}

/// The `Src` counters at those halves of a face, `Dst`'s and the fidelity phase at zero.
fn half_rwc(a_half: u32, b_half: u32) -> Instruction {
    let row = |half| {
        if half == 0 {
            Bits::ZERO
        } else {
            Bits::of::<8>()
        }
    };
    Setrwc {
        src_a: Bits::ONE,
        src_a_val: row(a_half),
        src_b: Bits::ONE,
        src_b_val: row(b_half),
        dst: Bits::ONE,
        fidelity: Bits::ONE,
        ..Setrwc::ZERO
    }
    .encode()
}

/// One pass of a product into `dst_row`, on to the next fidelity phase.
fn mul(dst_row: Bits<10>) -> Elwmul {
    Elwmul {
        dst_row,
        addr_mod: crate::matmul::MATH_AM_PHASE,
        ..Elwmul::ZERO
    }
}

/// One pass of `op` over eight rows from `dst_row`, both banks kept.
fn eltwise(
    math: &mut Vec<Instruction>,
    banks: BothLoaded,
    op: MatrixEltwiseOp,
    dst_row: Bits<10>,
    broadcast: SrcBroadcast,
) -> BothLoaded {
    let (i, next) = match op {
        MatrixEltwiseOp::Add => {
            let add = Elwadd {
                dst_row,
                ..Elwadd::ZERO
            };
            banks.elwadd(add, broadcast)
        }
        MatrixEltwiseOp::Sub => {
            let sub = Elwsub {
                dst_row,
                ..Elwsub::ZERO
            };
            banks.elwsub(sub, broadcast)
        }
        MatrixEltwiseOp::Mul => banks.elwmul(mul(dst_row), broadcast),
    };
    math.push(i);
    next
}

pub(crate) fn build(
    alloc: &mut DramAlloc,
    a: &Placement,
    b: &Placement,
    dims: [usize; 2],
    config: Config,
    units: usize,
) -> Result<Work> {
    let l = kernel::plan_layout(1, kernel::Operands::Binary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let b_at = l.b_at.expect("a binary op has a second operand");
    let programs = programs(config);
    let out = DramTensor::alloc_elem(alloc, dims[0], dims[1], Elem::F32)?;
    out.set_pad(Pad::Undefined);
    let mut jobs = vec![vec![]; units];
    for tile in 0..out.placement.tiles() {
        // Read the original RHS tile. Face and RWC selection in the unpack/math
        // streams then broadcasts its valid row/column/scalar directly in SrcB.
        // No expanded GDDR tensor or per-datum coordinate metadata is needed.
        let cols = dims[1].div_ceil(32);
        let rhs_tile = match config.broadcast {
            SrcBroadcast::None => tile,
            SrcBroadcast::Row => tile % cols,
            SrcBroadcast::Column => tile / cols,
            SrcBroadcast::Scalar => 0,
        };
        let gather = [(a, tile, l.a_at), (b, rhs_tile, b_at)]
            .map(|(p, tile, at)| {
                let slot = p.slot(tile);
                words::Move {
                    op: words::MoveOp::Read,
                    channel: u32::from(slot.channel().index()),
                    port: 0,
                    offset: slot.offset() as u32,
                    l1: at as u32,
                    len: slot.len() as u32,
                }
                .encode()
            })
            .to_vec();
        let mut scatter = vec![record::WriteRun {
            first: tile as u32,
            count: 1,
            at: l.out_at as u32,
            ct: 0,
        }
        .encode()];
        scatter.extend(out.tensor_ref().encode());
        jobs[tile % units].extend([
            Step::List {
                what: "matrix elementwise gather",
                entries: gather,
            },
            Step::kernel(programs.clone(), l.init.clone(), None),
            Step::List {
                what: "matrix elementwise scatter",
                entries: scatter,
            },
        ]);
    }
    let desc = crate::graph::OpDesc::placed("matrix eltwise", [a, b], [&out.placement]);
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_isa::dm::op;
    #[test]
    fn chain_streams_reuse_registers_and_submit_only_two_reads_one_write() {
        use tt_isa::dram::Dram;
        for first in [
            MatrixEltwiseOp::Add,
            MatrixEltwiseOp::Sub,
            MatrixEltwiseOp::Mul,
        ] {
            for tail in [
                MatrixChainTail::WithRhs(MatrixEltwiseOp::Add),
                MatrixChainTail::WithLhs(MatrixEltwiseOp::Sub),
                MatrixChainTail::Square,
            ] {
                for precision in [SrcPrecision::Tf32, SrcPrecision::Bf16] {
                    for simulated in [false, true] {
                        let config = Config {
                            packed: false,
                            simulated,
                            precision,
                            fidelity: Fidelity::HiFi4,
                            op: first,
                            broadcast: SrcBroadcast::None,
                            tail: Some(tail),
                        };
                        let made = programs(config);
                        assert_eq!(made.id(), programs(config).id());
                        let program = made.roles();
                        let math = &program[1];
                        let count =
                            |name| math.iter().filter(|i| i.def().mnemonic() == name).count();
                        assert_eq!(
                            count("MOVD2A"),
                            if matches!(tail, MatrixChainTail::WithRhs(_)) {
                                16
                            } else {
                                0
                            }
                        );
                        assert_eq!(
                            count("MOVD2B"),
                            if matches!(tail, MatrixChainTail::WithRhs(_)) {
                                0
                            } else {
                                16
                            }
                        );
                        assert_eq!(
                            count("MOVB2A"),
                            if tail == MatrixChainTail::Square {
                                16
                            } else {
                                0
                            }
                        );
                        assert_eq!(count("ZEROACC"), 9);
                        assert!(math
                            .iter()
                            .filter(|i| i.def().mnemonic().starts_with("ELW"))
                            .all(|i| i.word() & (3 << 22) == 0));
                        assert_eq!(
                            math.iter()
                                .filter(|i| i.def().mnemonic() == "SETRWC"
                                    && i.word() & i.def().field("FlipSrcA").unwrap().place(1) != 0)
                                .count(),
                            4
                        );
                        assert_eq!(
                            math.iter()
                                .filter(|i| i.def().mnemonic() == "SETRWC"
                                    && i.word() & i.def().field("FlipSrcB").unwrap().place(1) != 0)
                                .count(),
                            4
                        );
                        assert!(math.iter().all(|i| !i.def().mnemonic().starts_with("SFP")));
                        let mut alloc = DramAlloc::new(&Dram::from_usable_mask(1));
                        let a = DramTensor::alloc(&mut alloc, 37, 65).unwrap();
                        let b = DramTensor::alloc(&mut alloc, 37, 65).unwrap();
                        let before = alloc.free_bytes();
                        let work = build(
                            &mut alloc,
                            &a.placement,
                            &b.placement,
                            [37, 65],
                            Config {
                                packed: false,
                                simulated,
                                precision,
                                fidelity: Fidelity::HiFi4,
                                op: first,
                                broadcast: SrcBroadcast::None,
                                tail: Some(tail),
                            },
                            2,
                        )
                        .unwrap();
                        assert_eq!(
                            before - alloc.free_bytes(),
                            work.out.placement.tiles() as u64 * tt_isa::dm::TILE_SLOT
                        );
                        for steps in &work.jobs {
                            for tile in steps.chunks_exact(3) {
                                let Step::List { entries, .. } = &tile[0] else {
                                    panic!("gather")
                                };
                                assert_eq!(entries.len(), 2);
                                assert!(entries.iter().all(|e| e[0] == op::READ));
                                assert!(matches!(tile[1], Step::Kernel { .. }));
                                let Step::List { entries, .. } = &tile[2] else {
                                    panic!("scatter")
                                };
                                assert_eq!(
                                    entries.iter().filter(|e| e[0] == record::WRITE_RUN).count(),
                                    1
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Audit submitted arithmetic: device numerical gates then establish
    /// execution. A route tag or absence of downloads alone is insufficient.
    #[test]
    fn cached_streams_issue_matrix_consumers_and_release_each_face_once() {
        for op in [
            MatrixEltwiseOp::Add,
            MatrixEltwiseOp::Sub,
            MatrixEltwiseOp::Mul,
        ] {
            for broadcast in [
                SrcBroadcast::None,
                SrcBroadcast::Row,
                SrcBroadcast::Column,
                SrcBroadcast::Scalar,
            ] {
                for precision in [SrcPrecision::Tf32, SrcPrecision::Bf16] {
                    for fidelity in [
                        Fidelity::Lo,
                        Fidelity::HiFi2,
                        Fidelity::HiFi3,
                        Fidelity::HiFi4,
                    ] {
                        let config = Config {
                            packed: false,
                            simulated: false,
                            precision,
                            fidelity,
                            op,
                            broadcast,
                            tail: None,
                        };
                        let made = programs(config);
                        assert_eq!(made.id(), programs(config).id());
                        let program = made.roles();
                        let math = &program[1];
                        let elw: Vec<_> = math
                            .iter()
                            .filter(|i| i.def().mnemonic().starts_with("ELW"))
                            .collect();
                        assert_eq!(
                            elw.len(),
                            8 * if op == MatrixEltwiseOp::Mul {
                                fidelity.phases() as usize
                            } else {
                                1
                            }
                        );
                        assert_eq!(elw.iter().filter(|i| i.word() & (3 << 22) != 0).count(), 4);
                        assert!(math.iter().all(|i| !i.def().mnemonic().starts_with("SFP")));
                        for i in elw {
                            assert_eq!((i.word() >> 19) & 1, u32::from(broadcast.column()));
                            assert_eq!((i.word() >> 20) & 1, u32::from(broadcast.row()));
                        }
                        assert!(math.iter().any(|i| i.def().mnemonic() == "ZEROACC"));
                    }
                }
            }
        }
    }
}
