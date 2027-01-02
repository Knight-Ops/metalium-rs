//! The packer's own rounding of FP32 `Dst` to BF16: its early format conversion where it reads `Dst` in BF16
//! (`THCON_SEC0_REG1_In_data_format`), as `Packers/FormatConversion.md`'s `RoundExp8` has it. To nearest, a
//! tie away from zero; a NaN becomes an infinity, and a subnormal (unless it rounds up to a normal value)
//! and `-0` become `+0`.
//!
//! `ALU_FORMAT_SPEC_REG2_Dstacc` has to name the format too on ttsim (divergence row 131). On silicon it does
//! nothing: both forms give the same bits.
//!
//! The control reads `Dst` in FP32, whose late conversion cuts; ttsim refuses it (row 117).
use tt_isa::{
    backend::{self, Before, ConfigWords},
    cfg::generated::{alu, thcon},
    tile::{L1Format, TileImage},
};
use tt_kernels::datapath::{
    self, pack_config, state_id, thread_config, tile_unpack_config, unpack_tile_to_dst,
};
use tt_kernels::sfpu::kernel;
use tt_tests::data::lcg_word;
use tt_tests::harness::{self, Dev, Roles, Run};

/// `RoundExp8` with BF16's seven mantissa bits and deterministic rounding.
fn model(x: u32) -> u16 {
    let sign = x & 0x8000_0000;
    let mut magnitude = x & 0x7fff_0000;
    if (x >> 8) & 0xff >= 0x80 {
        magnitude += 0x1_0000;
    }
    let bits = match magnitude {
        0x7f80_0000.. => sign | 0x7f80_0000,
        0..0x0080_0000 => 0,
        _ => sign | magnitude,
    };
    (bits >> 16) as u16
}

/// The late conversion alone: the high half, a subnormal a zero of its sign.
fn cut(x: u32) -> u16 {
    let kept = match x & 0x7f80_0000 {
        0 => x & 0x8000_0000,
        _ => x,
    };
    (kept >> 16) as u16
}

/// A tile of FP32 patterns: every special one beside what it rounds to, then noise.
fn patterns(seed: u64) -> Vec<u32> {
    const HIGH: [u32; 12] = [
        0x0000, 0x0001, 0x007e, 0x007f, 0x0080, 0x3f80, 0x3f81, 0x3fff, 0x7f7e, 0x7f7f, 0x7f80,
        0x7fc0,
    ];
    const LOW: [u32; 8] = [
        0x0000, 0x0001, 0x7f00, 0x7fff, 0x8000, 0x8001, 0x80ff, 0xffff,
    ];
    let special = HIGH
        .iter()
        .flat_map(|h| LOW.iter().map(move |l| h << 16 | l));
    let signed = special.flat_map(|x| [x, x | 0x8000_0000]);
    let mut state = seed;
    let noise = std::iter::repeat_with(move || {
        let x = lcg_word(&mut state);
        // A quarter of them ties.
        match x & 3 {
            0 => x & 0xffff_0000 | 0x8000,
            _ => x,
        }
    });
    signed.chain(noise).take(1024).collect()
}

/// How the packer makes BF16 of FP32 `Dst`.
#[derive(Clone, Copy, Debug)]
enum Pack {
    Rounded,
    /// With `Dstacc` naming the format too.
    RoundedAndNamed,
    Cut,
}

/// `bits` unpacked to FP32 `Dst` and packed as BF16.
fn packed(dev: &mut Dev<'_>, bits: &[u32], how: Pack) -> Vec<u16> {
    let layout = kernel::plan_layout(1, kernel::Operands::Unary).unwrap();
    let image = TileImage::new(datapath::tile_descriptor(), L1Format::Fp32).unwrap();
    let mut input = vec![0u8; image.total_bytes()];
    for (i, &word) in bits.iter().enumerate() {
        let at = image.datum_bit_offset(i) / 8;
        input[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    let mut up = thread_config();
    up.extend(datapath::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.a_at);
    up.extend(datapath::config_program(&words));
    up.extend(unpack_tile_to_dst(layout.a_at, 0));
    up.push(backend::wait_for_unpacker0(Before::EVERYTHING));
    let bf16 = L1Format::Bf16.code().unwrap();
    let mut words = ConfigWords::new();
    pack_config(&mut words, layout.out_at + 16);
    match how {
        Pack::Cut => {
            let field = thcon::THCON_SEC0_REG1_Out_data_format;
            words.set(field, bf16).unwrap();
        }
        Pack::Rounded | Pack::RoundedAndNamed => datapath::round_to_bf16(&mut words),
    }
    if matches!(how, Pack::RoundedAndNamed) {
        words.set(alu::ALU_FORMAT_SPEC_REG2_Dstacc, bf16).unwrap();
    }
    let mut pack = vec![state_id()];
    pack.extend(datapath::config_program(&words));
    pack.extend(datapath::pack_rows(64));
    pack.push(backend::wait_for_packer(Before::EVERYTHING));
    let out_at = u64::from(layout.out_at) + 16;
    let out = harness::run(
        dev,
        &Run::roles(Roles {
            unpack: &up,
            math: &[state_id()],
            pack: &pack,
        })
        .stage(&[(layout.a_at.into(), &input), (out_at, &[0xa5; 2048])])
        .read_back(&[(out_at, 2048)]),
    );
    let halves = out.l1[0].chunks_exact(2);
    halves.map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

#[test]
fn the_packer_rounds_fp32_to_the_nearest_bf16() {
    let silicon = cfg!(feature = "silicon");
    harness::in_device(|dev| {
        for tile in 0..8 {
            let bits = patterns(2 * tile + 1);
            let want: Vec<u16> = bits.iter().map(|&x| model(x)).collect();
            let forms = [Pack::RoundedAndNamed, Pack::Rounded];
            for &how in &forms[..if silicon { 2 } else { 1 }] {
                let got = packed(dev, &bits, how);
                for ((&x, &got), &want) in bits.iter().zip(&got).zip(&want) {
                    assert_eq!(got, want, "{x:#010x}, {how:?}");
                }
            }
            let high: Vec<u16> = bits.iter().map(|&x| cut(x)).collect();
            assert!(high != want, "nothing to round");
            if silicon {
                let got = packed(dev, &bits, Pack::Cut);
                let wrong = (0..1024).find(|&i| got[i] != high[i]);
                assert_eq!(wrong.map(|i| (bits[i], got[i])), None, "cut");
            }
        }
    });
}
