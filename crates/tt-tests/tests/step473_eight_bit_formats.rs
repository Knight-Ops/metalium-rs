//! The unpacker's one-byte and two-byte formats that nothing here stores yet, every one-byte pattern of each
//! into `SrcA` and out through `MOVA2D`: FP8 in both of its modes, INT8, UINT8 and INT16.
//!
//! The claims:
//! - **FP8 is two formats.** `Unp_LF8_4b_exp` picks between five exponent bits and two of mantissa, and four
//!   and three: the second is the FP8 (E4M3) of checkpoints. Each of its normal values arrives as the FP16
//!   of the same value, held here to the checkpoint decoder (`tt_models::fp8`). Its fourteen subnormals
//!   arrive as zero.
//! - **INT8 and UINT8 are one code**, told apart by `SrcAUnsigned`.
//! - **INT16** arrives as it is.
//!
//! The controls: each pair's two modes differ on the same bytes, so the mode bit is what is read.
//!
//! The codes are Wormhole's (`Unpackers/FormatConversion.md`). On ttsim this gate shows that its Blackhole reads them
//! the same; until it has run on a card, `L1Format::code` claims none of them.

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::{alu, thcon};
use tt_isa::isa::generated::encode;
use tt_isa::matrix::Banks;
use tt_isa::tile::{L1Format, TileImage};
use tt_kernels::datapath::{self, Unpacker};
use tt_models::fp8::e4m3;
use tt_tests::harness::{self, Roles, Run};

const INT16: u32 = 9;
const FP8: u32 = 10;
const INT8: u32 = 14;

/// What an unpack is told besides its format's code.
#[derive(Clone, Copy, Debug, Default)]
struct Mode {
    four_bit_exponent: bool,
    unsigned: bool,
}

/// `Dst`, read as FP32, after 128 datums of `format` went through `SrcA`.
fn through_srca(
    dev: &mut harness::Dev<'_>,
    (format, code, mode): (L1Format, u32, Mode),
    datums: &[u32],
) -> Vec<u32> {
    assert_eq!(datums.len(), 128);
    let descriptor = datapath::flat_descriptor(128).with_in_data_format_raw(code);
    let image = TileImage::new(descriptor, format).unwrap();
    let mut bytes = vec![0u8; image.total_bytes()];
    let width = (format.datum_bits() / 8) as usize;
    for (i, d) in datums.iter().enumerate() {
        let at = image.datum_bit_offset(i) / 8;
        bytes[at..at + width].copy_from_slice(&d.to_le_bytes()[..width]);
    }
    let mut up = datapath::src_thread_config();
    let mut words = ConfigWords::new();
    datapath::unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        descriptor,
        datapath::STAGE,
        code,
    );
    let bits = [
        (alu::ALU_ACC_CTRL_Fp32_enabled, true),
        (
            thcon::THCON_SEC0_REG1_Unp_LF8_4b_exp,
            mode.four_bit_exponent,
        ),
        (alu::ALU_FORMAT_SPEC_REG0_SrcAUnsigned, mode.unsigned),
    ];
    for (field, on) in bits {
        words.set(field, on.into()).unwrap();
    }
    up.extend(datapath::config_program(&words));
    up.push(datapath::set_adc_x(Unpacker::SrcA, 0, 127));
    let (instruction, banks) = Banks::after_reset()
        .unpack_a(encode::UnpacrRegular::ZERO.multi_context_mode(1))
        .unwrap();
    up.push(instruction);
    let mut math = tt_kernels::matmul::math_prelude();
    let (instruction, banks) = banks.mova2d(encode::Mova2D::ZERO.move8_rows(1)).unwrap();
    math.push(instruction);
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.push(banks.release_a().unwrap().0);
    let roles = Roles {
        unpack: &up,
        math: &math,
        pack: &[],
    };
    let stage = [(datapath::STAGE, &bytes[..])];
    let out = harness::run(dev, &Run::roles(roles).stage(&stage).dump_rows(8));
    (0..128).map(|i| out.dst_at(i / 16, i % 16)).collect()
}

/// Every one-byte pattern in one mode.
fn every_byte(dev: &mut harness::Dev<'_>, format: L1Format, code: u32, mode: Mode) -> Vec<u32> {
    let halves = [0..128, 128..256].map(|half| half.collect::<Vec<u32>>());
    halves
        .iter()
        .flat_map(|half| through_srca(dev, (format, code, mode), half))
        .collect()
}

/// An FP16 pattern as `MOVA2D` leaves it in a 32-bit `Dst`: its own five exponent bits where FP32 has eight,
/// a subnormal flushed.
fn fp16_in_dst(bits: u16) -> u32 {
    let bits = u32::from(bits);
    match bits >> 10 & 31 {
        0 => 0,
        e => (bits >> 15) << 31 | e << 23 | (bits & 0x3ff) << 13,
    }
}

/// The value such a pattern has.
fn value(dst: u32) -> f32 {
    let e = (dst >> 23 & 0xff) as i32;
    if e == 0 {
        return 0.0;
    }
    let m = 1.0 + (dst & 0x7f_ffff) as f32 / (1 << 23) as f32;
    m * 2f32.powi(e - 15) * if dst >> 31 == 1 { -1.0 } else { 1.0 }
}

#[test]
fn fp8_with_four_exponent_bits_is_a_checkpoint_s() {
    harness::in_device(|dev| {
        let four = Mode {
            four_bit_exponent: true,
            ..Mode::default()
        };
        let got = every_byte(dev, L1Format::Fp8, FP8, four);
        for (byte, &dst) in (0..=255u8).zip(&got) {
            match byte & 0x7f {
                0..8 => assert_eq!(dst, 0, "{byte:#04x} is zero or subnormal"),
                0x7f => assert_eq!(dst & 0x7f_ffff, 0x7f_e000, "{byte:#04x}, the NaN"),
                _ => assert_eq!(value(dst), e4m3(byte), "{byte:#04x}"),
            }
            assert!(byte < 128 || dst == 0 || dst >> 31 == 1, "{byte:#04x}");
        }
        // The control: the other mode reads the same bytes as other values.
        let five = every_byte(dev, L1Format::Fp8, FP8, Mode::default());
        for (byte, &dst) in (0..=255u16).zip(&five) {
            // An FP16 cut to its top byte; all ones is filled with ones.
            let fill = if byte & 0x7f == 0x7f { 0xff } else { 0 };
            assert_eq!(dst, fp16_in_dst(byte << 8 | fill), "{byte:#04x}, e5m2");
        }
        // Both read 0x40 as 2, and agree on nothing else.
        let alike: Vec<usize> = (8..127).filter(|&i| got[i] == five[i]).collect();
        assert_eq!(alike, [0x40]);
    });
}

#[test]
fn the_small_integers_arrive_as_they_are() {
    harness::in_device(|dev| {
        // An integer "8": its magnitude in the mantissa of an FP16 of exponent 16.
        let integer = |sign: u32, m: u32| match m {
            0 => 0,
            m => sign << 31 | 16 << 23 | m << 13,
        };
        let signed = every_byte(dev, L1Format::Int8, INT8, Mode::default());
        let unsigned = Mode {
            unsigned: true,
            ..Mode::default()
        };
        let unsigned = every_byte(dev, L1Format::Uint8, INT8, unsigned);
        for byte in 0..256u32 {
            let i = byte as usize;
            assert_eq!(signed[i], integer(byte >> 7, byte & 0x7f), "{byte} as i8");
            assert_eq!(unsigned[i], integer(0, byte), "{byte} as u8");
        }
        // 16 bits: the low byte where FP32's exponent is, the high one its sign and mantissa's top, so
        // `MOVA2D`'s flush takes those whose low byte is zero.
        let datums: Vec<u32> = (0..128).map(|i| (i * 0x0205) & 0xffff).collect();
        let got = through_srca(dev, (L1Format::Int16, INT16, Mode::default()), &datums);
        for (&d, got) in datums.iter().zip(got) {
            let want = match d & 0xff {
                0 => 0,
                low => (d >> 15) << 31 | low << 23 | (d >> 8 & 0x7f) << 16,
            };
            assert_eq!(got, want, "{d:#06x}");
        }
    });
}
