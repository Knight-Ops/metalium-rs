use super::raw_kernels::{decay_masks_code, prep_g_beta_code, raw_kernels, G_SCAN_ROW};
use super::*;
use crate::matmul::Fidelity;
use crate::sfpu::interp::Vector;

fn to_tile(vals: &[f32; 1024]) -> Vec<u32> {
    let mut t = vec![0u32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let face = (r / 16) * 2 + (c / 16);
            t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
        }
    }
    t
}

fn from_tile(t: &[u32]) -> [f32; 1024] {
    let mut v = [0f32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let face = (r / 16) * 2 + (c / 16);
            v[r * 32 + c] = f32::from_bits(t[face * 256 + (r % 16) * 16 + (c % 16)]);
        }
    }
    v
}

#[test]
fn prep_g_beta_and_decay_masks_match_host_formula() {
    let mut g_in = [0f32; 1024];
    let mut b_in = [0f32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let s = ((r * 37 + c * 17) as f32) * 0.013;
            g_in[r * 32 + c] = -0.02 - (s.sin().abs() * 0.08);
            b_in[r * 32 + c] = 0.05 + (s.cos().abs() * 0.9);
        }
    }
    for col in [0u32, 1, 7, 15, 16, 23, 31] {
        let mut m = Vector::new();
        m.put_tile(sk::A_ROW as usize, &to_tile(&g_in));
        m.put_tile(sk::B_ROW as usize, &to_tile(&b_in));
        m.run(&prep_g_beta_code(col, false).expand()).unwrap();
        let got_beta = from_tile(&m.tile(sk::B_ROW as usize));
        let got_scan = from_tile(&m.tile(G_SCAN_ROW as usize));
        let got_grow = from_tile(&m.tile(sk::OUT_ROW as usize));
        let got_gamma = from_tile(&m.tile(sk::C_ROW as usize));
        let got_tail = from_tile(&m.tile(sk::SPILL_ROW as usize));

        let mut big_g = [0f32; 32];
        let mut acc = 0.0f32;
        for r in 0..32 {
            acc += g_in[r * 32 + col as usize];
            big_g[r] = acc;
        }
        for r in 0..32 {
            for c in 0..32 {
                let i = r * 32 + c;
                assert_eq!(
                    got_beta[i].to_bits(),
                    b_in[r * 32 + col as usize].to_bits(),
                    "col {col} beta[{r},{c}]"
                );
                assert!(
                    (got_scan[i] - big_g[r]).abs() <= 1e-6 * (1.0 + big_g[r].abs()),
                    "col {col} scan[{r},{c}]: {} vs {}",
                    got_scan[i],
                    big_g[r]
                );
                assert!(
                    (got_grow[i] - big_g[r].exp()).abs() <= 1e-6 * (1.0 + big_g[r].exp()),
                    "col {col} grow[{r},{c}]"
                );
                assert!(
                    (got_gamma[i] - big_g[31].exp()).abs() <= 1e-6 * (1.0 + big_g[31].exp()),
                    "col {col} gamma[{r},{c}]"
                );
                let want_tail = (big_g[31] - big_g[r]).exp();
                assert!(
                    (got_tail[i] - want_tail).abs() <= 1e-6 * (1.0 + want_tail.abs()),
                    "col {col} tail[{r},{c}]"
                );
            }
        }

        if col == 7 {
            let mut m2 = Vector::new();
            m2.put_tile(sk::A_ROW as usize, &m.tile(G_SCAN_ROW as usize));
            m2.run(&decay_masks_code(false).expand()).unwrap();
            let got_strict = from_tile(&m2.tile(sk::OUT_ROW as usize));
            let got_lower = from_tile(&m2.tile(sk::C_ROW as usize));
            for r in 0..32 {
                for c in 0..32 {
                    let i = r * 32 + c;
                    let e = (big_g[r] - big_g[c]).exp();
                    if r > c {
                        assert!(
                            (got_strict[i] - e).abs() <= 1e-6 * (1.0 + e),
                            "strict[{r},{c}]: {} vs {e}",
                            got_strict[i]
                        );
                    } else {
                        assert_eq!(got_strict[i].to_bits(), 0, "strict[{r},{c}] must be +0");
                    }
                    if r >= c {
                        assert!(
                            (got_lower[i] - e).abs() <= 1e-6 * (1.0 + e),
                            "lower[{r},{c}]: {} vs {e}",
                            got_lower[i]
                        );
                    } else {
                        assert_eq!(got_lower[i].to_bits(), 0, "lower[{r},{c}] must be +0");
                    }
                }
            }
        }
    }
}

/// The exponentials a row or a tile shares are worked out once and stored across: each tile [`prep_g_beta_code`] and
/// [`decay_masks_code`] leave is the element-wise `EXP` of the whole tile of its arguments, every bit, for running
/// sums of any size, zero, infinite and NaN.
#[test]
fn shared_exponentials_are_the_element_wise_op_s_bit_for_bit() {
    use crate::sfpu::ops::{code_for, kind_sfpu};
    // `kind` of whole tiles.
    let whole = |kind, a: &[u32], b: &[u32]| {
        let (_, code) = code_for(kind, [0.0; 2], Broadcast::None).unwrap();
        let mut v = Vector::new();
        v.put_tile(sk::A_ROW as usize, a);
        v.put_tile(sk::B_ROW as usize, b);
        v.run(&code.expand()).unwrap();
        v.tile(sk::OUT_ROW as usize).to_vec()
    };
    let none = [0u32; 1024];
    let exp = |a: &[u32]| whole(kind_sfpu::EXP, a, &none);
    let less = |a: &[u32], b: &[u32]| whole(crate::kind::SUB, a, b);
    const INF: f32 = f32::INFINITY;
    const NAN: f32 = f32::from_bits(0xffc0_1234);
    // Steps of the sum: the rows' gates.
    let gates: [fn(usize) -> f32; 5] = [
        |r| -0.02 * r as f32,
        |r| if r % 2 == 0 { 30.0 } else { -33.0 },
        |r| [-0.0, 0.0, 1e-39, -1e-39][r % 4],
        |r| if r == 20 { -INF } else { -1.5 },
        |r| if r == 9 { NAN } else { 0.25 },
    ];
    for (n, gate) in gates.iter().enumerate() {
        let g = to_tile(&std::array::from_fn(|i| match i % 32 {
            5 => gate(i / 32),
            c => [INF, NAN, 7.0][c % 3],
        }));
        let mut m = Vector::new();
        m.put_tile(sk::A_ROW as usize, &g);
        m.put_tile(sk::B_ROW as usize, &g);
        m.run(&prep_g_beta_code(5, false).expand()).unwrap();
        let scan = m.tile(G_SCAN_ROW as usize).to_vec();
        let last = [scan[3 * 256 - 16]; 1024];
        let made = |row: u32| m.tile(row as usize).to_vec();
        assert_eq!(made(sk::OUT_ROW), exp(&scan), "grow, sums {n}");
        assert_eq!(made(sk::C_ROW), exp(&last), "gamma, sums {n}");
        assert_eq!(
            made(sk::SPILL_ROW),
            exp(&less(&last, &scan)),
            "tail, sums {n}"
        );

        let of = |r: usize, c: usize| 256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16;
        let mut columns = vec![0u32; 1024];
        for (r, c) in (0..1024).map(|i| (i / 32, i % 32)) {
            columns[of(r, c)] = scan[of(c, 0)];
        }
        let decay = exp(&less(&scan, &columns));
        let mut masks = Vector::new();
        masks.put_tile(sk::A_ROW as usize, &scan);
        masks.run(&decay_masks_code(false).expand()).unwrap();
        for (r, c) in (0..1024).map(|i| (i / 32, i % 32)) {
            let at = of(r, c);
            let want = |kept: bool| if kept { decay[at] } else { 0 };
            let [strict, lower] = [sk::OUT_ROW, sk::C_ROW].map(|t| masks.tile(t as usize)[at]);
            assert_eq!(
                [strict, lower],
                [want(r > c), want(r >= c)],
                "sums {n}, ({r}, {c})"
            );
        }
    }
}

#[test]
fn raw_kernel_roles_fit_program_cache() {
    let steps = raw_kernels([4, 2], 7, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into())
        .expect("raw_kernels [4, 2]");
    for (si, step) in steps.iter().enumerate() {
        if let Step::Kernel { programs, .. } = step {
            for (ti, role) in programs.roles().iter().enumerate() {
                if !role.is_empty() {
                    assert!(
                        crate::program_cache::admitted(role.len()),
                        "raw kernel step {si} role {ti} has {} words, exceeds program cache half",
                        role.len()
                    );
                }
            }
        }
    }
}
