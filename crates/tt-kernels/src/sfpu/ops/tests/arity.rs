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
        let (operands, code) = code_for(op, [-0.5, 0.5], Broadcast::None).unwrap();
        let loads = |tile: u32| {
            code.ins.iter().any(|i| {
                core::ptr::eq(i.def(), &defs::SFPLOAD)
                    && i.operand("Imm10").unwrap() / 64 == tile / 64
            })
        };
        assert_eq!(loads(B_ROW), operands != Operands::Unary, "{op:?}");
        // A staged program hands registers on there.
        if !op.is_staged() {
            assert_eq!(loads(C_ROW), operands == Operands::Ternary, "{op:?}");
        }
    }
}

/// `sig` gives an element type an operand, no more: an op of one operand names no second.
#[test]
fn every_kind_has_an_element_type_an_operand() {
    for op in SfpuOp::ALL {
        let arity = match op.operands() {
            Operands::Unary => 1,
            Operands::Ternary => 3,
            Operands::Binary | Operands::RowBroadcast | Operands::ColBroadcast => 2,
        };
        assert_eq!(op.sig().inputs.len(), arity, "{op:?}");
    }
}
