//! Which product of the blocked delta rule's wide part loses accuracy on the card
//! (`docs/plans/compute-bound-prefill.md` Q3): one head of `qwen35::delta_blocks_wide_with` and
//! `delta_blocks_composed`, evaluated on the host in f64, each class of product either exact
//! (f64, its result rounded to F32 as an accurate product's is) or as the Matrix Unit computes it
//! (`tt_tests::matrix_unit::dot`: TF32 operands, the measured group adder, HiFi4). Every stored
//! value is F32 in an arm with any card product. The reference is the token-at-a-time rule in f64.
//!
//! Host only (no card, no simulator): `cargo test --release -p tt-tests --test
//! probe_delta_blocks_products -- --ignored --nocapture`.

use tt_tests::matrix_unit::{dot, MEASURED};

/// The classes of product an arm switches.
#[derive(Clone, Copy)]
enum Class {
    /// `A = (beta K) K^T`.
    A,
    /// `T`'s products (`unit_lower_inverse`'s powers and merges, and a refinement's).
    T,
    /// `[W | U] = T [beta K exp(G) | beta V]`.
    Wu,
    /// `P = Q K^T`.
    P,
    /// The in-order part's four products.
    Rec,
}

#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    /// Which classes run as the card computes them (`A, T, Wu, P, Rec`).
    card: [bool; 5],
    block: usize,
    leaf: usize,
    /// One refinement step on `T`: `T += T (I - (I + A) T)`.
    refine: bool,
}

impl Arm {
    fn round(&self) -> bool {
        self.card.iter().any(|&c| c)
    }
}

#[derive(Clone)]
struct Mat {
    r: usize,
    c: usize,
    v: Vec<f64>,
}

impl Mat {
    fn zeros(r: usize, c: usize) -> Mat {
        Mat {
            r,
            c,
            v: vec![0.0; r * c],
        }
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.v[i * self.c + j]
    }
    fn set(&mut self, i: usize, j: usize, x: f64) {
        self.v[i * self.c + j] = x;
    }
    fn t(&self) -> Mat {
        let mut o = Mat::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                o.set(j, i, self.at(i, j));
            }
        }
        o
    }
    fn sub(&self, r0: usize, r: usize, c0: usize, c: usize) -> Mat {
        let mut o = Mat::zeros(r, c);
        for i in 0..r {
            for j in 0..c {
                o.set(i, j, self.at(r0 + i, c0 + j));
            }
        }
        o
    }
    fn put(&mut self, r0: usize, c0: usize, m: &Mat) {
        for i in 0..m.r {
            for j in 0..m.c {
                self.set(r0 + i, c0 + j, m.at(i, j));
            }
        }
    }
}

struct Ctx {
    arm: Arm,
}

impl Ctx {
    fn rd(&self, x: f64) -> f64 {
        if self.arm.round() {
            x as f32 as f64
        } else {
            x
        }
    }
    fn map(&self, a: &Mat, f: impl Fn(usize, usize, f64) -> f64) -> Mat {
        let mut o = a.clone();
        for i in 0..a.r {
            for j in 0..a.c {
                o.set(i, j, self.rd(f(i, j, a.at(i, j))));
            }
        }
        o
    }
    fn zip(&self, a: &Mat, b: &Mat, f: impl Fn(f64, f64) -> f64) -> Mat {
        assert_eq!((a.r, a.c), (b.r, b.c));
        self.map(a, |i, j, x| f(x, b.at(i, j)))
    }
    fn mm(&self, class: Class, a: &Mat, b: &Mat) -> Mat {
        assert_eq!(a.c, b.r);
        let card = self.arm.card[class as usize];
        let bt = b.t();
        let mut o = Mat::zeros(a.r, b.c);
        for i in 0..a.r {
            let row = &a.v[i * a.c..(i + 1) * a.c];
            let row32: Vec<f32> = row.iter().map(|&x| x as f32).collect();
            for j in 0..b.c {
                let col = &bt.v[j * bt.c..(j + 1) * bt.c];
                let x = if card {
                    let col32: Vec<f32> = col.iter().map(|&x| x as f32).collect();
                    // `a` is in0 (`SrcB`), `b` in1 (`SrcA`), as `dot` takes them.
                    f64::from(dot(&row32, &col32, MEASURED).0)
                } else {
                    self.rd(row.iter().zip(col).map(|(x, y)| x * y).sum())
                };
                o.set(i, j, x);
            }
        }
        o
    }

    /// `(I + a)^-1` of a strictly lower `a`, as `qwen35::unit_lower_inverse` computes it.
    fn inverse(&self, a: &Mat, leaf: usize) -> Mat {
        let c = a.r;
        if c > leaf {
            let half = (c / 2).div_ceil(leaf) * leaf;
            let t11 = self.inverse(&a.sub(0, half, 0, half), leaf);
            let t22 = self.inverse(&a.sub(half, c - half, half, c - half), leaf);
            let a21 = a.sub(half, c - half, 0, half);
            let t21 = self.mm(Class::T, &t22, &self.mm(Class::T, &a21, &t11));
            let t21 = self.map(&t21, |_, _, x| -x);
            let mut o = Mat::zeros(c, c);
            o.put(0, 0, &t11);
            o.put(half, half, &t22);
            o.put(half, 0, &t21);
            return o;
        }
        let neg = self.map(a, |_, _, x| -x);
        let mut inverse = self.map(&neg, |i, j, x| x + f64::from(u8::from(i == j)));
        let mut power = neg;
        let mut reach = 2;
        while reach < c {
            power = self.mm(Class::T, &power, &power);
            let step = self.mm(Class::T, &inverse, &power);
            inverse = self.zip(&inverse, &step, |x, y| x + y);
            reach *= 2;
        }
        inverse
    }
}

struct Head {
    q: Mat,
    k: Mat,
    v: Mat,
    g: Vec<f64>,
    beta: Vec<f64>,
    s: Mat,
}

/// The token-at-a-time rule in f64: outputs `[t, vd]` and the state after.
fn sequential(h: &Head) -> (Mat, Mat) {
    let (t, kd, vd) = (h.q.r, h.k.c, h.v.c);
    let mut s = h.s.clone();
    let mut out = Mat::zeros(t, vd);
    for i in 0..t {
        let d = h.g[i].exp();
        s.v.iter_mut().for_each(|x| *x *= d);
        for j in 0..vd {
            let pred: f64 = (0..kd).map(|a| h.k.at(i, a) * s.at(a, j)).sum();
            let delta = (h.v.at(i, j) - pred) * h.beta[i];
            for a in 0..kd {
                s.set(a, j, s.at(a, j) + h.k.at(i, a) * delta);
            }
        }
        for j in 0..vd {
            out.set(i, j, (0..kd).map(|a| h.q.at(i, a) * s.at(a, j)).sum());
        }
    }
    (out, s)
}

/// The token-at-a-time rule as the card's token op computes it: F32 values, `k S` and `q S` as
/// Matrix Unit products (the outer product `k^T delta` has one term, exact before its F32 add).
fn sequential_card(h: &Head) -> (Mat, Mat) {
    let (t, kd, vd) = (h.q.r, h.k.c, h.v.c);
    let r = |x: f64| x as f32 as f64;
    let mut s = h.s.clone();
    let mut out = Mat::zeros(t, vd);
    for i in 0..t {
        let d = r(h.g[i].exp());
        s.v.iter_mut().for_each(|x| *x = r(*x * d));
        let k: Vec<f32> = (0..kd).map(|a| h.k.at(i, a) as f32).collect();
        let q: Vec<f32> = (0..kd).map(|a| h.q.at(i, a) as f32).collect();
        let st = s.t();
        for j in 0..vd {
            let col: Vec<f32> = st.v[j * kd..(j + 1) * kd]
                .iter()
                .map(|&x| x as f32)
                .collect();
            let pred = f64::from(dot(&k, &col, MEASURED).0);
            let delta = r(r(h.v.at(i, j) - pred) * h.beta[i]);
            for a in 0..kd {
                s.set(a, j, r(s.at(a, j) + r(h.k.at(i, a) * delta)));
            }
        }
        let st = s.t();
        for j in 0..vd {
            let col: Vec<f32> = st.v[j * kd..(j + 1) * kd]
                .iter()
                .map(|&x| x as f32)
                .collect();
            out.set(i, j, f64::from(dot(&q, &col, MEASURED).0));
        }
    }
    (out, s)
}

/// The blocked rule under `arm`: outputs and the state after.
fn blocked(h: &Head, arm: Arm) -> (Mat, Mat) {
    let x = Ctx { arm };
    let (t, kd, vd, c) = (h.q.r, h.k.c, h.v.c, arm.block);
    assert_eq!(t % c, 0);
    let mut s = x.map(&h.s, |_, _, v| v);
    let mut out = Mat::zeros(t, vd);
    for b in 0..t / c {
        let r0 = b * c;
        let q = x.map(&h.q.sub(r0, c, 0, kd), |_, _, v| v);
        let k = x.map(&h.k.sub(r0, c, 0, kd), |_, _, v| v);
        let v = x.map(&h.v.sub(r0, c, 0, vd), |_, _, v| v);
        let beta: Vec<f64> = h.beta[r0..r0 + c].iter().map(|&v| x.rd(v)).collect();
        let mut big_g = vec![0.0; c];
        let mut run = 0.0;
        for i in 0..c {
            run = x.rd(run + x.rd(h.g[r0 + i]));
            big_g[i] = run;
        }
        let decay = |offset: usize| {
            x.map(&Mat::zeros(c, c), |i, j, _| {
                if j + offset > i {
                    0.0
                } else {
                    x.rd(big_g[i] - big_g[j]).exp()
                }
            })
        };
        let (strict, lower) = (decay(1), decay(0));
        let kbeta = x.map(&k, |i, _, v| v * beta[i]);
        let kt = k.t();
        let a = x.zip(&x.mm(Class::A, &kbeta, &kt), &strict, |p, m| p * m);
        let mut tm = x.inverse(&a, arm.leaf);
        if arm.refine {
            let at = x.mm(Class::T, &a, &tm);
            let resid = x.map(&x.zip(&tm, &at, |p, q| p + q), |i, j, v| {
                f64::from(u8::from(i == j)) - v
            });
            let fix = x.mm(Class::T, &tm, &resid);
            tm = x.zip(&tm, &fix, |p, q| p + q);
        }
        let grow: Vec<f64> = big_g.iter().map(|&v| x.rd(v.exp())).collect();
        let mut rhs = Mat::zeros(c, kd + vd);
        rhs.put(0, 0, &x.map(&kbeta, |i, _, v| v * grow[i]));
        rhs.put(0, kd, &x.map(&v, |i, _, v| v * beta[i]));
        let wu = x.mm(Class::Wu, &tm, &rhs);
        let (w, u) = (wu.sub(0, c, 0, kd), wu.sub(0, c, kd, vd));
        let p = x.zip(&x.mm(Class::P, &q, &kt), &lower, |p, m| p * m);
        let qg = x.map(&q, |i, _, v| v * grow[i]);
        let last = big_g[c - 1];
        let gamma = x.rd(last.exp());
        let kdt = x
            .map(&k, |i, _, v| v * x.rd(x.rd(last - big_g[i]).exp()))
            .t();
        let fresh = x.zip(&u, &x.mm(Class::Rec, &w, &s), |p, q| p - q);
        let o = x.zip(
            &x.mm(Class::Rec, &qg, &s),
            &x.mm(Class::Rec, &p, &fresh),
            |p, q| p + q,
        );
        out.put(r0, 0, &o);
        let add = x.mm(Class::Rec, &kdt, &fresh);
        s = x.zip(&x.map(&s, |_, _, v| v * gamma), &add, |p, q| p + q);
    }
    (out, s)
}

/// A deterministic stream of uniforms in `[lo, hi)`.
fn uniform(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            lo + (hi - lo) * ((x >> 40) as f64 / (1u64 << 24) as f64)
        })
        .collect()
}

fn unit_rows(mut m: Mat, scale: f64) -> Mat {
    for row in m.v.chunks_mut(m.c) {
        let n = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        row.iter_mut().for_each(|v| *v = *v / n * scale);
    }
    m
}

/// Keys the unit sum of a shared direction (weight `mix`) and their own; F32 inputs, as the
/// card's are.
fn head(seed: u64, t: usize, mix: f64, beta_lo: f64, g_lo: f64) -> Head {
    let (kd, vd) = (128, 128);
    let mat = |r, c, s, lo, hi| Mat {
        r,
        c,
        v: uniform(s, r * c, lo, hi),
    };
    let f32ize = |mut m: Mat| {
        m.v.iter_mut().for_each(|x| *x = *x as f32 as f64);
        m
    };
    let q = f32ize(unit_rows(
        mat(t, kd, seed, -1.0, 1.0),
        (kd as f64).powf(-0.5),
    ));
    let shared = uniform(seed + 9, kd, -1.0, 1.0);
    let mut k = mat(t, kd, seed + 1, -1.0, 1.0);
    for row in k.v.chunks_mut(kd) {
        row.iter_mut()
            .zip(&shared)
            .for_each(|(a, b)| *a = (1.0 - mix) * *a + mix * b);
    }
    let k = f32ize(unit_rows(k, 1.0));
    let f32v = |v: Vec<f64>| v.into_iter().map(|x| x as f32 as f64).collect::<Vec<_>>();
    Head {
        q,
        k,
        v: f32ize(mat(t, vd, seed + 3, -1.0, 1.0)),
        g: f32v(uniform(seed + 5, t, g_lo, 0.0)),
        beta: f32v(uniform(seed + 6, t, beta_lo, 1.0)),
        s: f32ize(mat(kd, vd, seed + 4, -0.3, 0.3)),
    }
}

fn rel(a: &Mat, b: &Mat) -> f64 {
    let num: f64 = a.v.iter().zip(&b.v).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = b.v.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

/// The worst row's relative error.
fn worst_row(a: &Mat, b: &Mat) -> f64 {
    (0..a.r)
        .map(|i| rel(&a.sub(i, 1, 0, a.c), &b.sub(i, 1, 0, b.c)))
        .fold(0.0, f64::max)
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

#[test]
#[ignore = "host measurement probe: cargo test --release -p tt-tests --test probe_delta_blocks_products -- --ignored --nocapture"]
fn probe_which_product_loses_the_wide_part() {
    let card = [true; 5];
    let except = |i: &[usize]| {
        let mut c = card;
        i.iter().for_each(|&i| c[i] = false);
        c
    };
    let arm = |name, card, block, leaf, refine| Arm {
        name,
        card,
        block,
        leaf,
        refine,
    };
    let arms = [
        arm("all f64", [false; 5], 32, 4, false),
        arm("all card", card, 32, 4, false),
        arm("card, exact A", except(&[0]), 32, 4, false),
        arm("card, exact T", except(&[1]), 32, 4, false),
        arm("card, exact WU", except(&[2]), 32, 4, false),
        arm("card, exact A+T", except(&[0, 1]), 32, 4, false),
        arm("card, exact A+T+WU", except(&[0, 1, 2]), 32, 4, false),
        arm("card, exact P", except(&[3]), 32, 4, false),
        arm("card, exact rec", except(&[4]), 32, 4, false),
        arm("card, refine T", card, 32, 4, true),
        arm("card, block 16", card, 16, 4, false),
        arm("card, leaf 2", card, 32, 2, false),
        arm("card, leaf 8", card, 32, 8, false),
        arm("card, leaf 1", card, 32, 1, false),
    ];
    // (family, mix, beta's floor, log decay's floor)
    let families = [
        ("random", 0.0, 0.0, -0.3),
        ("alike 0.5", 0.5, 0.5, -0.1),
        ("alike 0.8", 0.8, 0.5, -0.1),
        ("alike 0.95", 0.95, 0.9, -0.02),
    ];
    let t = 128;
    let seeds = [11u64, 23, 37, 41];
    for (family, mix, beta_lo, g_lo) in families {
        println!("\n{family} keys, {t} rows, {} seeds", seeds.len());
        println!("| arm | out median | out max | worst row max | state median | state max |");
        println!("|---|--:|--:|--:|--:|--:|");
        let heads: Vec<(Head, (Mat, Mat))> = seeds
            .iter()
            .map(|&s| {
                let h = head(s, t, mix, beta_lo, g_lo);
                let r = sequential(&h);
                (h, r)
            })
            .collect();
        {
            let (mut o, mut w, mut st) = (vec![], vec![], vec![]);
            for (h, (ro, rs)) in &heads {
                let (bo, bs) = sequential_card(h);
                o.push(rel(&bo, ro));
                w.push(worst_row(&bo, ro));
                st.push(rel(&bs, rs));
            }
            println!(
                "| token rule, card | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {:.2e} |",
                median(o.clone()),
                o.iter().copied().fold(0.0, f64::max),
                w.iter().copied().fold(0.0, f64::max),
                median(st.clone()),
                st.iter().copied().fold(0.0, f64::max),
            );
        }
        for a in arms {
            let (mut o, mut w, mut st) = (vec![], vec![], vec![]);
            for (h, (ro, rs)) in &heads {
                let (bo, bs) = blocked(h, a);
                o.push(rel(&bo, ro));
                w.push(worst_row(&bo, ro));
                st.push(rel(&bs, rs));
            }
            println!(
                "| {} | {:.2e} | {:.2e} | {:.2e} | {:.2e} | {:.2e} |",
                a.name,
                median(o.clone()),
                o.iter().copied().fold(0.0, f64::max),
                w.iter().copied().fold(0.0, f64::max),
                median(st.clone()),
                st.iter().copied().fold(0.0, f64::max),
            );
        }
    }
}
