//! What one session leaves in the Vector Unit does not reach the next.
//!
//! The unit keeps its lane flags, `LaneConfig`, constants and macros between programs and processes.
//! Its soft reset (`SOFT_RESET_0` bit 10) would clear them, but on Blackhole nothing may ask for it
//! (`tt_isa::tensix::BACKEND_PULSE_MASK`), so `session::reset_thread_state` runs
//! `datapath::vector_unit_reset` instead. Here:
//!
//! - **The program** puts every register at its reset value from a state in which no store reaches
//!   `Dst`. Without it the same probe reads zeros.
//! - **A session** opened on a tile left in that state adds as it did before, which the session that
//!   left it does not (silicon only: `reset_thread_state` does nothing on ttsim).

use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sfpu;
use tt_kernels::datapath::vector_unit_reset;
use tt_tests::harness::{self, Run};

/// `MOD1_IMM16_IS_VALUE` (`SFPCONFIG.md`).
const VALUE: u32 = 1;
/// `LaneConfig.BLOCK_DEST_WR_FROM_SFPU`: no `SFPSTORE` writes `Dst`.
const BLOCK_STORES: u32 = 1 << 4;

/// Registers of nonsense, stores blocked, and two scopes left open with every lane off.
fn dirty() -> Vec<Instruction> {
    let config = |imm, target, mod1| [encode::sfpconfig(imm, target, mod1).unwrap(), sfpu::nop()];
    let mut p = Vec::new();
    for l in 0..8 {
        p.extend(sfpu::load_f32(l, 7.5f32.to_bits()).unwrap());
    }
    p.push(sfpu::nop());
    for l in 11..15 {
        p.extend(config(0, l, 0));
    }
    // ttsim refuses the bit; there the lanes left off below block the stores alone.
    if harness::ON_SILICON {
        p.extend(config(BLOCK_STORES, 15, VALUE));
    }
    p.extend([encode::sfppushc(0, 0).unwrap(); 2]);
    p.push(encode::sfpencc(1, 0, 2 | 8).unwrap());
    p
}

/// Each register the reset sets, with its value (`SoftReset.md`).
const RESET: [(u32, u32); 12] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (11, 0xbf80_0000),
    (12, 0x3b00_0000),
    (13, 0xbf2c_c4c7),
    (14, 0xbeb0_8ff9),
];

/// Four registers to `Dst`, a group of four rows each. By way of `LReg[0]`, stored first where it is
/// one of them: an `SFPSTORE` of `LReg[12]` and up is a write of a macro template.
fn probe(registers: &[(u32, u32)]) -> Vec<Instruction> {
    let mut p = Vec::new();
    for (group, &(l, _)) in registers.iter().enumerate() {
        if l != 0 {
            p.push(encode::sfpmov(l, 0, 0).unwrap());
            p.push(sfpu::nop());
        }
        for c in [0, sfpu::DST_ODD_COLUMNS] {
            let at = (group as u32 * 4) | c;
            p.push(sfpu::store(0, sfpu::store_format::FP32, 0, at).unwrap());
        }
    }
    p.push(tt_isa::backend::wait_for_sfpu(tt_isa::backend::Before::EVERYTHING).unwrap());
    p
}

#[test]
fn the_program_puts_the_vector_unit_at_its_reset_values() {
    for registers in RESET.chunks(4) {
        for reset in [true, false] {
            harness::in_device(|dev| {
                let reset_program = vector_unit_reset();
                let between = if reset {
                    reset_program.clone()
                } else {
                    Vec::new()
                };
                let program = [dirty(), between, probe(registers)].concat();
                let got = harness::run(dev, &Run::new(&program).dump_rows(16)).dst;
                // As found, for the next gate on the tile.
                harness::run(dev, &Run::new(&reset_program));
                // The control: nothing the probe stores arrives, on `Dst` rows cleared before.
                let want: Vec<u32> = registers
                    .iter()
                    .flat_map(|&(_, value)| [if reset { value } else { 0 }; 64])
                    .collect();
                assert_eq!(got, want, "{registers:?}, reset {reset}");
            });
        }
    }
    // A zero register reads as the control's zero: a store of the state left, unblocked, does not.
    harness::in_device(|dev| {
        let mut program = dirty();
        program.push(encode::sfpencc(2, 0, 2 | 8).unwrap());
        program.extend([encode::sfpconfig(0, 15, VALUE).unwrap(), sfpu::nop()]);
        program.extend(probe(&RESET[..4]));
        let got = harness::run(dev, &Run::new(&program).dump_rows(16)).dst;
        harness::run(dev, &Run::new(&vector_unit_reset()));
        assert_eq!(got, [7.5f32.to_bits(); 256]);
    });
}

#[cfg(feature = "silicon")]
#[test]
fn a_session_does_not_inherit_the_vector_unit_of_the_last() {
    use tt_kernels::runtime::{Kernel, Schedule};
    use tt_kernels::session::{Session, TileChoice};
    harness::assert_on_silicon();
    let with_session = |f: &dyn Fn(&mut Session<tt_kmd::Kmd>)| {
        tt_ttsim::fork_scope(|| {
            let mut s = Session::open_card(
                tt_tests::backend::device_index(),
                tt_firmware_images::ROLES,
                TileChoice::Exactly(2, 3),
            )
            .unwrap_or_else(|e| panic!("{e}"));
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            f(&mut s);
        })
        .unwrap_or_else(|e| panic!("{e}"));
    };
    let (rows, cols) = (32, 64);
    let x: Vec<f32> = (0..rows * cols).map(|i| i as f32 - 700.0).collect();
    let want: Vec<f32> = x.iter().map(|x| x + x).collect();
    let sum = |s: &mut Session<tt_kmd::Kmd>| {
        let a = s.upload(&x, rows, cols).unwrap();
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let c = s.eltwise(add, &a, Some(&a)).unwrap();
        s.download(&c).unwrap()
    };
    with_session(&|s| {
        assert_eq!(sum(s), want);
        let dirty = dirty();
        let kernel = Kernel {
            dump_rows: 0,
            ..Kernel::new([&[], &dirty, &[]], Schedule::InOrder)
        };
        s.run(&kernel, harness::BUDGET).unwrap();
        // The control: this session's next sum is not one.
        assert_ne!(sum(s), want, "vacuous: the state left does no harm");
    });
    with_session(&|s| assert_eq!(sum(s), want));
}
