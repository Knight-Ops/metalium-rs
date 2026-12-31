//! Our instruction encodings against tt-metal's LLK, the vendor's own Blackhole
//! encodings (`tt_llk_blackhole/common/inc/ckernel_ops.h`, `TT_OP_*` macros).
//!
//! The generated table comes from the specification's diagrams. Twice a field sat one bit
//! lower on Blackhole than the specification then drew it, and applied the wrong operand
//! silently: `MVMUL`'s `AddrMod` (divergence row 42), and `MOVB2D`'s `Move4Rows`, found
//! here -- the whole of what row 38 recorded as ttsim "moving one row" -- along with the
//! `AddrMod` of every Matrix Unit instruction LLK encodes with `addr_mode << 14`, and
//! `ZEROACC`'s `use_32_bit_mode`. The specification now draws them as they were measured
//! (`xtask/src/gen_isa/measured.rs`, `CORROBORATED`). `GMPOOL`/`GAPOOL` keep `AddrMod` at
//! 15, and have bit 19 (LLK's `instr_mod19`) at 1. The LLK macros are a second,
//! independent source that runs on these chips, so every encoding the datapath emits is
//! checked against one.
//!
//! Each case builds the same instruction twice: through our encoder, and from
//! the LLK macro's shifts, transcribed with the macro named.

use tt_isa::backend::{self, Before, Until};
use tt_isa::isa::generated::encode;
use tt_isa::sfpu;

/// `TT_OP(opcode, params)`: the opcode in the top byte.
fn op(opcode: u32, params: u32) -> u32 {
    (opcode << 24) | params
}

#[test]
fn the_datapath_encodings_agree_with_llk() {
    let cases: &[(&str, u32, u32)] = &[
        // TT_OP_MOVA2D(dest_32b_lo<<23, src<<17, addr_mode<<14, instr_mod<<12, dst); MOV_8_ROWS = 2
        (
            "MOVA2D Move8Rows",
            encode::Mova2D::ZERO.move8_rows(1).encode().unwrap().word(),
            op(0x12, 2 << 12),
        ),
        (
            "MOVA2D rows",
            encode::Mova2D::ZERO
                .src_row(5)
                .dst_row(8)
                .encode()
                .unwrap()
                .word(),
            op(0x12, (5 << 17) | 8),
        ),
        (
            "MOVA2D AddrMod",
            encode::Mova2D::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x12, 1 << 14),
        ),
        // TT_OP_MOVB2D(dest_32b_lo<<23, src<<17, addr_mode<<14, instr_mod<<11, dst)
        // MOV_1_ROW_D0_BRCST = 1, MOV_8_ROW_BRCST = 2, MOV_4_ROWS = 4
        (
            "MOVB2D Move4Rows",
            encode::Movb2D::ZERO.move4_rows(1).encode().unwrap().word(),
            op(0x13, 4 << 11),
        ),
        (
            "MOVB2D BroadcastCol0",
            encode::Movb2D::ZERO
                .broadcast_col0(1)
                .encode()
                .unwrap()
                .word(),
            op(0x13, 1 << 11),
        ),
        (
            "MOVB2D Broadcast1RowTo8",
            encode::Movb2D::ZERO
                .broadcast1_row_to8(1)
                .encode()
                .unwrap()
                .word(),
            op(0x13, 2 << 11),
        ),
        (
            "MOVB2D AddrMod",
            encode::Movb2D::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x13, 1 << 14),
        ),
        (
            "MOVB2D rows",
            encode::Movb2D::ZERO
                .src_row(3)
                .dst_row(2)
                .encode()
                .unwrap()
                .word(),
            op(0x13, (3 << 17) | 2),
        ),
        // TT_OP_MOVD2A: as MOVA2D, opcode 0x08
        (
            "MOVD2A rows",
            encode::Movd2A::ZERO
                .src_row(1)
                .dst_row(1)
                .encode()
                .unwrap()
                .word(),
            op(0x08, (1 << 17) | 1),
        ),
        // p_movd2a::MOV_4_ROWS = 2 at instr_mod<<12
        (
            "MOVD2A Move4Rows",
            encode::Movd2A::ZERO.move4_rows(1).encode().unwrap().word(),
            op(0x08, 2 << 12),
        ),
        (
            "MOVD2A AddrMod",
            encode::Movd2A::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x08, 1 << 14),
        ),
        // TT_OP_MOVD2B: as MOVD2A, opcode 0x0a; p_movd2b::MOV_4_ROWS = 2
        (
            "MOVD2B Move4Rows",
            encode::Movd2B::ZERO.move4_rows(1).encode().unwrap().word(),
            op(0x0a, 2 << 12),
        ),
        (
            "MOVD2B AddrMod",
            encode::Movd2B::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x0a, 1 << 14),
        ),
        // TT_OP_MOVB2A(srca<<17, addr_mode<<14, instr_mod<<12, srcb); p_movb2a::MOV_4_ROWS = 2
        (
            "MOVB2A rows",
            encode::movb2_a(5, 0, 0, 3).unwrap().word(),
            op(0x0b, (5 << 17) | 3),
        ),
        (
            "MOVB2A Move4Rows",
            encode::movb2_a(0, 0, 1, 0).unwrap().word(),
            op(0x0b, 2 << 12),
        ),
        (
            "MOVB2A AddrMod",
            encode::movb2_a(0, 1, 0, 0).unwrap().word(),
            op(0x0b, 1 << 14),
        ),
        // TT_OP_ZEROACC(clear_mode<<19, use_32_bit_mode<<18, clear_zero_flags<<17, addr_mode<<14, where); CLR_ALL = 3
        (
            "ZEROACC CLR_ALL",
            // (mode, use_dst32b, addr_mod, imm10)
            encode::zeroacc(3, 0, 0, 0).unwrap().word(),
            op(0x10, 3 << 19),
        ),
        // TT_OP_ZEROACC: use_32_bit_mode<<18, addr_mode<<14, where
        (
            "ZEROACC use_32_bit_mode",
            encode::zeroacc(0, 1, 0, 0).unwrap().word(),
            op(0x10, 1 << 18),
        ),
        (
            "ZEROACC AddrMod",
            encode::zeroacc(0, 0, 1, 5).unwrap().word(),
            op(0x10, (1 << 14) | 5),
        ),
        // TT_OP_ELWADD/ELWSUB/ELWMUL(clear_dvalid<<22, dest_accum_en<<21, instr_mod19<<19, addr_mode<<14, dst)
        (
            "ELWADD",
            encode::Elwadd::ZERO
                .add_dst(1)
                .broadcast_src_b_row(1)
                .addr_mod(1)
                .dst_row(3)
                .encode()
                .unwrap()
                .word(),
            op(0x28, (1 << 21) | (2 << 19) | (1 << 14) | 3),
        ),
        (
            "ELWSUB",
            encode::Elwsub::ZERO
                .broadcast_src_b_col0(1)
                .addr_mod(1)
                .encode()
                .unwrap()
                .word(),
            op(0x30, (1 << 19) | (1 << 14)),
        ),
        (
            "ELWMUL",
            encode::Elwmul::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x27, 1 << 14),
        ),
        // TT_OP_DOTPV: as ELWADD, opcode 0x29
        (
            "DOTPV",
            encode::dotpv(0, 0, 1, 2).unwrap().word(),
            op(0x29, (1 << 14) | 2),
        ),
        // TT_OP_SHIFTXB(addr_mode<<14, rot_shift<<10, shift_row)
        (
            "SHIFTXB",
            encode::shiftxb(1, 1, 7).unwrap().word(),
            op(0x18, (1 << 14) | (1 << 10) | 7),
        ),
        // TT_OP_MOVDBGA2D: as MOVA2D, opcode 0x09
        (
            "MOVDBGA2D",
            encode::Movdbga2D::ZERO
                .move8_rows(1)
                .addr_mod(1)
                .encode()
                .unwrap()
                .word(),
            op(0x09, (2 << 12) | (1 << 14)),
        ),
        // TT_OP_GMPOOL/GAPOOL(clear_dvalid<<22, instr_mod19<<19, pool_addr_mode<<15, max_pool_index_en<<14, dst):
        // AddrMod is at 15 and instr_mod19 is 1.
        (
            "GMPOOL",
            encode::Gmpool::ZERO
                .addr_mod(1)
                .arg_max(1)
                .dst_row(4)
                .encode()
                .unwrap()
                .word(),
            op(0x33, (1 << 19) | (1 << 15) | (1 << 14) | 4),
        ),
        (
            "GAPOOL",
            encode::gapool(0, 0, 1, 4).unwrap().word(),
            op(0x34, (1 << 19) | (1 << 15) | 4),
        ),
        // TT_OP_MVMUL(clear_dvalid<<22, instr_mod19<<19, addr_mode<<14, dst)
        (
            "MVMUL AddrMod",
            encode::Mvmul::ZERO.addr_mod(1).encode().unwrap().word(),
            op(0x26, 1 << 14),
        ),
        // TT_OP_SETADCXX(CntSetMask<<21, x_end2<<10, x_start)
        (
            "SETADCXX",
            encode::Setadcxx::ZERO
                .u0(1)
                .x1_val(19)
                .encode()
                .unwrap()
                .word(),
            op(0x5e, (1 << 21) | (19 << 10)),
        ),
        // TT_OP_SETRWC(clear_ab_vld<<22, rwc_cr<<18, rwc_d<<14, rwc_b<<10, rwc_a<<6, BitMask)
        (
            "SETRWC",
            encode::Setrwc::ZERO
                .src_a(1)
                .src_a_val(8)
                .encode()
                .unwrap()
                .word(),
            op(0x37, (8 << 6) | 1),
        ),
        // TT_OP_UNPACR(block<<23, ..., OvrdThreadId<<7, SetDatValid<<6, ..., Last)
        (
            "UNPACR SrcA",
            encode::UnpacrRegular::ZERO
                .which_unpacker(0)
                .multi_context_mode(1)
                .flip_src(1)
                .encode()
                .unwrap()
                .word(),
            op(0x42, (1 << 7) | (1 << 6) | 1),
        ),
        (
            "UNPACR SrcB",
            encode::UnpacrRegular::ZERO
                .which_unpacker(1)
                .multi_context_mode(1)
                .flip_src(1)
                .encode()
                .unwrap()
                .word(),
            op(0x42, (1 << 23) | (1 << 7) | (1 << 6) | 1),
        ),
        // TT_OP_PACR(..., ReadIntfSel<<8, ..., Last)
        (
            "PACR",
            encode::Pacr::ZERO
                .read_intf_sel(0b1111)
                .last(1)
                .encode()
                .unwrap()
                .word(),
            op(0x41, (0b1111 << 8) | 1),
        ),
        // TT_OP_STALLWAIT(stall_res<<15, wait_res)
        (
            "STALLWAIT",
            backend::stallwait(Before::UNPACKER, Until::UNPACKER0_BUSY).word(),
            op(0xa2, (8 << 15) | 2),
        ),
        // TT_OP_SFPLOAD / TT_OP_SFPSTORE(lreg<<20, instr_mod0<<16, sfpu_addr_mode<<13, dest_reg_addr)
        (
            "SFPLOAD",
            sfpu::load(2, 0, 0, 4).unwrap().word(),
            op(0x70, (2 << 20) | 4),
        ),
        (
            "SFPSTORE",
            sfpu::store(2, 3, 1, 4).unwrap().word(),
            op(0x72, (2 << 20) | (3 << 16) | (1 << 13) | 4),
        ),
    ];
    let wrong: Vec<String> = cases
        .iter()
        .filter(|(_, ours, llk)| ours != llk)
        .map(|(n, ours, llk)| format!("{n}: ours {ours:#010x}, LLK {llk:#010x}"))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// LLK's Blackhole `addr_mode` is three bits at 14 in every Matrix Unit macro
/// that has one (`TT_*_VALID`: `is_valid(addr_mode, 3)`), selecting entries 0..7.
/// Pooling's `pool_addr_mode` starts at 15, and LLK's validity check leaves it four bits
/// (`is_valid(pool_addr_mode, 4)`), up to `instr_mod19`; the specification draws three.
#[test]
fn every_matrix_unit_addr_mod_matches_llks_matrix_or_pooling_field() {
    use tt_isa::isa::generated::defs;
    let matrix = [
        &defs::MVMUL,
        &defs::MOVA2D,
        &defs::MOVB2D,
        &defs::MOVD2A,
        &defs::MOVD2B,
        &defs::MOVB2A,
        &defs::MOVDBGA2D,
        &defs::ELWADD,
        &defs::ELWSUB,
        &defs::ELWMUL,
        &defs::DOTPV,
        &defs::SHIFTXB,
        &defs::ZEROACC,
        &defs::GMPOOL,
        &defs::GAPOOL,
    ];
    for d in matrix {
        assert!(d.provenance().is_documented_for_blackhole(), "{}", d.key());
        let f = d
            .field("AddrMod")
            .unwrap_or_else(|| panic!("{} has no AddrMod", d.key()));
        let expected = if ["GMPOOL_BH", "GAPOOL_BH"].contains(&d.key()) {
            (15, 3)
        } else {
            (14, 3)
        };
        assert_eq!((f.first_bit(), f.width()), expected, "{}", d.key());
    }
}
