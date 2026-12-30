//! `operands` against the programs.

use tt_isa::isa::generated::defs;

use crate::sfpu::kernel::{B_ROW, C_ROW};

use super::super::*;

/// Each operation's program loads the tiles of the operands it is said to take and of no other, so the shape check
/// and the kernel cannot disagree.
#[test]
fn a_program_loads_the_operands_it_takes() {
    for &op in SfpuOp::ALL {
        // Scalars any kind takes: `CLAMP`'s bounds uncrossed.
        let (operands, code) = code2(op.number(), [-0.5, 0.5]).unwrap();
        let loads = |tile: u32| {
            code.ins.iter().any(|i| {
                core::ptr::eq(i.def(), &defs::SFPLOAD)
                    && i.operand("Imm10").unwrap() / 64 == tile / 64
            })
        };
        assert_eq!(loads(B_ROW), operands != Operands::Unary, "{op:?}");
        // A staged program hands registers on there.
        if !is_staged(op.number()) {
            assert_eq!(loads(C_ROW), operands == Operands::Ternary, "{op:?}");
        }
    }
}

/// `elems` gives an element type an operand, no more: an op of one operand names no second.
#[test]
fn every_kind_has_an_element_type_an_operand() {
    for k in 0..=0x1ff {
        let arity = match operands(k) {
            None => continue,
            Some(Operands::Unary) => 1,
            Some(Operands::Ternary) => 3,
            Some(Operands::Binary | Operands::RowBroadcast | Operands::ColBroadcast) => 2,
        };
        assert_eq!(elems(k).inputs.len(), arity, "kind {k:#x}");
    }
}
