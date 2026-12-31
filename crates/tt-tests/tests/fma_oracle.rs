//! Is `tt_isa::numerics::fma_bh` really the specification's model?
//!
//! `fma_bh` is written by hand, and hand ports drift. This links the **page's own C** —
//! `MAD` of `VectorUnitMAD.md`, compiled by `build.rs` from the tree `PINS.toml` pins —
//! and compares the two over a large deterministic sample, every pair of edge values, and
//! sums built to land beside the smallest normal.
//!
//! That makes the oracle the document rather than a copy of it. The device gates assert
//! results against `fma_bh` bit for bit, so an error here would be invisible and would look
//! like a hardware finding.

#![cfg(have_spec_models)]

use tt_isa::numerics::fma_bh;
use tt_tests::fma_edges::{below_half_the_smallest_normal, near_the_smallest_normal, Rng};

// Named explicitly rather than relying on `build.rs`'s `cargo:rustc-link-lib` to
// reach this target: that directive is emitted for the package, and an integration
// test is a separate crate that did not pick it up.
#[link(name = "specmodels", kind = "static")]
extern "C" {
    fn mad_blackhole(a: u32, b: u32, c: u32) -> u32;
    fn mad_wormhole(a: u32, b: u32, c: u32) -> u32;
}

fn page(x: u32, y: u32, z: u32) -> u32 {
    // SAFETY: `build.rs` compiles it with the signature declared above. It takes and returns
    // integers, and its only state is a thread-local naming the architecture, which it sets.
    unsafe { mad_blackhole(x, y, z) }
}

fn page_wormhole(x: u32, y: u32, z: u32) -> u32 {
    // SAFETY: as `mad_blackhole` in `page`.
    unsafe { mad_wormhole(x, y, z) }
}

#[track_caller]
fn same(x: u32, y: u32, z: u32) {
    let (got, want) = (fma_bh(x, y, z), page(x, y, z));
    assert_eq!(
        got, want,
        "fma_bh({x:#010x}, {y:#010x}, {z:#010x}) = {got:#010x}, the page says {want:#010x}"
    );
}

#[test]
fn the_port_matches_the_page_over_a_large_sample() {
    let mut rng = Rng(0x5EED_1234_5678_9ABC);
    for _ in 0..2_000_000 {
        same(rng.float_bits(), rng.float_bits(), rng.float_bits());
    }
}

/// Sums that cancel, for every distance between the exponents that the alignment treats
/// differently: a random triple rarely has its two terms within 32 places of each other.
#[test]
fn the_port_matches_the_page_where_the_terms_cancel() {
    let mut rng = Rng(0xCA9C_E100_0000_0001);
    for _ in 0..2_000_000 {
        let (x, y) = (rng.next_u32(), rng.next_u32());
        let p_e = ((x >> 23) & 255) as i32 + ((y >> 23) & 255) as i32 - 127;
        let z_e = (p_e + (rng.next_u32() % 70) as i32 - 35).clamp(0, 254) as u32;
        let near = (f32::from_bits(x) * f32::from_bits(y)).to_bits() & 0x7f_ffff;
        // Half of them against the product's own mantissa, a few units away.
        let z_m = match rng.next_u32() % 2 {
            0 => near.wrapping_add(rng.next_u32() % 9).wrapping_sub(4) & 0x7f_ffff,
            _ => rng.next_u32() & 0x7f_ffff,
        };
        let sign = !(x ^ y) & 0x8000_0000;
        same(x, y, sign | (z_e << 23) | z_m);
    }
}

#[test]
fn the_port_matches_the_page_on_every_edge_value() {
    const VALUES: [u32; 20] = [
        0x0000_0000,
        0x0000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x00ff_ffff,
        0x0100_0000,
        0x1fff_ffff,
        0x2000_0000,
        0x3f7f_ffff,
        0x3f80_0000,
        0x3f80_0001,
        0x4000_0000,
        0x5f80_0000,
        0x7f00_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7f80_0001,
        0x7fc0_0000,
        0x7fff_ffff,
    ];
    let signed: Vec<u32> = VALUES.iter().flat_map(|v| [*v, v | 0x8000_0000]).collect();
    for &x in &signed {
        for &y in &signed {
            for &z in &signed {
                same(x, y, z);
            }
        }
    }
}

/// A sum a hair under 2^-127 is a zero of its sign. Stopping one place short of normal
/// whatever the sum's size, as the port once did, rounds it up to 2^-126.
#[test]
fn a_sum_just_below_half_the_smallest_normal_is_zero() {
    let cases = below_half_the_smallest_normal(4_000);
    for &(x, y, z) in &cases {
        same(x, y, z);
        assert_eq!(
            fma_bh(x, y, z) & 0x7fff_ffff,
            0,
            "({x:#010x}, {y:#010x}, {z:#010x})"
        );
    }
    let negative = cases
        .iter()
        .filter(|&&(x, y, z)| fma_bh(x, y, z) == 0x8000_0000)
        .count();
    assert!(
        negative > 1_000 && negative < 3_000,
        "both signs: {negative}"
    );
}

#[test]
fn the_port_matches_the_page_around_the_smallest_normal() {
    let mut normal = 0;
    let mut zero = 0;
    for (x, y, z) in near_the_smallest_normal(400_000) {
        same(x, y, z);
        match fma_bh(x, y, z) & 0x7fff_ffff {
            0 => zero += 1,
            0x0080_0000..=0x00ff_ffff => normal += 1,
            _ => {}
        }
    }
    assert!(
        normal > 10_000 && zero > 10_000,
        "the sample straddles the boundary: {normal} normal, {zero} zero"
    );
}

/// The port is not merely an expensive `f32::mul_add`.
///
/// Without this the differentials above would pass on a port that had quietly become the
/// host's own arithmetic, which would make every device gate vacuous. Each case asserts
/// the divergence as well as the value.
#[test]
fn the_model_diverges_from_the_host_where_the_page_says_it_does() {
    #[track_caller]
    fn diverges(x: u32, y: u32, z: u32) -> u32 {
        same(x, y, z);
        let model = fma_bh(x, y, z);
        let host = f32::from_bits(x)
            .mul_add(f32::from_bits(y), f32::from_bits(z))
            .to_bits();
        assert_ne!(
            model, host,
            "fma_bh({x:#010x}, {y:#010x}, {z:#010x}) = {model:#010x}, and the host \
             agrees; this case does not demonstrate a divergence"
        );
        model
    }

    // "an exponent of 0 is zero (so a denormal is zero)"; the host keeps them.
    assert_eq!(diverges(0x0000_0001, 2.0f32.to_bits(), 0), 0);
    // "a result below the normal range is a zero of its sign".
    assert_eq!(diverges(0x0080_0000, 0.5f32.to_bits(), 0), 0);
    // "A product that saturated counts as an infinity": 2^64 * 2^64 - FLT_MAX is 2^104.
    assert_eq!(diverges(0x5f80_0000, 0x5f80_0000, 0xff7f_ffff), 0x7f80_0000);
    // "... but on Blackhole not against an infinity c", so no NaN.
    assert_eq!(fma_bh(0x5f80_0000, 0x5f80_0000, 0xff80_0000), 0xff80_0000);

    // And the sign of a zero result: `-1.0 * 0.0` is `+0` unless the addend is
    // `-0`, which is why `tt_isa::sfpu::mul` passes `-0` (divergence row C).
    assert_eq!(fma_bh(0xbf80_0000, 0x0000_0000, 0x0000_0000), 0x0000_0000);
    assert_eq!(
        tt_isa::numerics::mul_bh(0xbf80_0000, 0x0000_0000),
        0x8000_0000,
        "mul_bh passes -0 as the addend, which is what preserves the sign"
    );
}

/// The page's Wormhole branch is another function: the port matching the Blackhole one says
/// something about Blackhole.
#[test]
fn the_page_s_wormhole_model_is_not_the_blackhole_one() {
    // A product that overflows against the opposite infinity is a NaN there.
    let x = 0x5f80_0000;
    assert_ne!(page_wormhole(x, x, 0xff80_0000), page(x, x, 0xff80_0000));
    // And ordinary arithmetic is the same.
    let (three, two) = (3.0f32.to_bits(), 2.0f32.to_bits());
    assert_eq!(page_wormhole(three, two, 0), page(three, two, 0));
    assert_eq!(fma_bh(three, two, 0), 6.0f32.to_bits());

    let mut rng = Rng(0x0BAD_C0DE);
    let differ = (0..200_000)
        .filter(|_| {
            let (x, y, z) = (rng.float_bits(), rng.float_bits(), rng.float_bits());
            page_wormhole(x, y, z) != fma_bh(x, y, z)
        })
        .count();
    assert!(differ > 1_000, "only {differ} of 200,000 differ");
}
