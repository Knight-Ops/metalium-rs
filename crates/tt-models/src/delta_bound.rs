//! The chunkwise (WY) delta rule's exact value and a rigorous bound on any evaluation's error
//! (qwen4-loop 6.13a): the oracle and tolerance of `qwen35::delta_rule_chunkwise` on flex and on
//! the card, derived, not guessed.
//!
//! Each quantity is computed in f64 (`v`) beside a componentwise bound `e` on both the f64
//! value's and the evaluated one's distance from the exact value, from the evaluation's units
//! ([`Units`]): a product of `K` terms, each input rounded first (`input`), its sum by any order
//! (`gamma_K` of `acc`); an element-wise operation one rounding (`elem`); `exp` within `exp`
//! relative. With `m = |v| + e` and `l = max(|v| - e, 0)` bounding the exact value's magnitude
//! above and below:
//! - a product: `e = (m_A + e_A)(1 + input) (m_B + e_B)(1 + input)(1 + gamma_K) - l_A l_B`;
//! - an element-wise product: the same with `K = 1` and `elem`;
//! - a sum or difference: `e_A + e_B + elem (|v| + e_A + e_B)`;
//! - `exp`: `exp(v + e)(1 + exp) - exp(v - e)`.
//!
//! Since every unit bounds the f64 evaluation's own (`2^-53` each) as well, two evaluations lie
//! within `2 e` of each other: the gate's tolerance.

/// The rounding units of an evaluation.
#[derive(Clone, Copy, Debug)]
pub struct Units {
    /// The relative rounding of a product's inputs before it (0: taken as they are).
    pub input: f64,
    /// The unit of a product's sum (any order: `gamma_K`).
    pub acc: f64,
    /// The unit of an element-wise operation.
    pub elem: f64,
    /// The relative error of `exp`.
    pub exp: f64,
    /// A product's alignment error relative to the sum of its terms' magnitudes, whatever `K`
    /// (the Matrix Unit's group quantum; 0 where terms are rounded alone).
    pub term: f64,
}

impl Units {
    /// burn-flex in F32: inputs as they are, round-to-nearest (`2^-24`), `exp` within an ulp.
    pub const FLEX_F32: Units = Units {
        input: 0.0,
        acc: f32::EPSILON as f64 / 2.0,
        elem: f32::EPSILON as f64 / 2.0,
        exp: f32::EPSILON as f64,
        term: 0.0,
    };

    /// The card under the reference contract (HiFi4, F32 operands, `tt_tests::matrix_unit`'s
    /// measured group adder, `docs/learnings/silicon-operating-notes.md` "Matmul accumulation"):
    /// - inputs: `A` read with 10 fraction bits and `B` with 9 (TF32 slices, truncated): `2^-9`;
    /// - each 8-term group of a phase aligned to `2^(e_max - 10)`, each term rounded to half of
    ///   it: at most `8 2^(e_max - 11) <= 2^-8 max |ab|` a group in the high-slice phase, and
    ///   `2^-5`, `2^-7`, `2^-12` of that in the three low-slice phases (their exponents 5, 7 and
    ///   12 lower): `term = 2^-8 (1 + 2^-4)`, against the group's and so the product's term sum;
    /// - an ulp of `Dst` an add (`acc = 2^-23`, at most `K` adds);
    /// - element-wise operations (the SFPU's and the F32 scan's) within an ulp (`2^-23`), `exp`
    ///   within `tt_kernels::sfpu::ops::EXP_BOUND` (1.3e-7; restated here, tt-models does not
    ///   depend on tt-kernels).
    pub const CARD_HIFI4: Units = Units {
        input: 1.0 / 512.0,
        acc: f32::EPSILON as f64,
        elem: f32::EPSILON as f64,
        exp: 1.3e-7,
        term: (1.0 + 1.0 / 16.0) / 256.0,
    };
}

/// A value with its componentwise error bound, row-major `[rows, cols]`.
#[derive(Clone, Debug)]
pub struct Bounded {
    pub rows: usize,
    pub cols: usize,
    pub v: Vec<f64>,
    pub e: Vec<f64>,
}

const F64_UNIT: f64 = f64::EPSILON / 2.0;

fn gamma(k: usize, u: f64) -> f64 {
    let ku = k as f64 * u;
    assert!(ku < 0.5, "gamma_{k} of {u}");
    ku / (1.0 - ku)
}

impl Bounded {
    /// Exact values (the inputs).
    pub fn exact(rows: usize, cols: usize, v: Vec<f64>) -> Self {
        assert_eq!(v.len(), rows * cols);
        Self {
            rows,
            cols,
            e: vec![0.0; v.len()],
            v,
        }
    }

    fn zeros(rows: usize, cols: usize) -> Self {
        Self::exact(rows, cols, vec![0.0; rows * cols])
    }

    fn upper(&self, i: usize) -> f64 {
        self.v[i].abs() + self.e[i]
    }

    fn lower(&self, i: usize) -> f64 {
        (self.v[i].abs() - self.e[i]).max(0.0)
    }

    fn at(&self, r: usize, c: usize) -> usize {
        r * self.cols + c
    }

    /// `self^T`.
    pub fn t(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let (a, b) = (self.at(r, c), out.at(c, r));
                out.v[b] = self.v[a];
                out.e[b] = self.e[a];
            }
        }
        out
    }

    /// `self b`.
    pub fn matmul(&self, b: &Self, u: Units) -> Self {
        assert_eq!(self.cols, b.rows, "a product's inner sizes");
        let k = self.cols;
        let grow = (1.0 + u.input.max(F64_UNIT)).powi(2)
            * (1.0 + gamma(k, u.acc.max(F64_UNIT)))
            * (1.0 + u.term);
        let mut out = Self::zeros(self.rows, b.cols);
        for r in 0..self.rows {
            for c in 0..b.cols {
                let (mut v, mut hi, mut lo) = (0.0, 0.0, 0.0);
                for j in 0..k {
                    let (x, y) = (self.at(r, j), b.at(j, c));
                    v += self.v[x] * b.v[y];
                    hi += (self.upper(x) + self.e[x]) * (b.upper(y) + b.e[y]);
                    lo += self.lower(x) * b.lower(y);
                }
                let o = out.at(r, c);
                out.v[o] = v;
                out.e[o] = (hi * grow - lo).max(0.0);
            }
        }
        out
    }

    /// Element by element, `f` of the two values and the operation's bound from theirs.
    fn zip(
        &self,
        b: &Self,
        f: impl Fn(f64, f64) -> f64,
        bound: impl Fn(&Self, &Self, usize) -> f64,
    ) -> Self {
        assert_eq!(
            (self.rows, self.cols),
            (b.rows, b.cols),
            "element-wise shapes"
        );
        let mut out = Self::zeros(self.rows, self.cols);
        for i in 0..self.v.len() {
            out.v[i] = f(self.v[i], b.v[i]);
            out.e[i] = bound(self, b, i);
        }
        out
    }

    /// `self * b`, element by element.
    pub fn mul(&self, b: &Self, u: Units) -> Self {
        let grow = 1.0 + u.elem.max(F64_UNIT);
        self.zip(
            b,
            |x, y| x * y,
            |a, b, i| {
                ((a.upper(i) + a.e[i]) * (b.upper(i) + b.e[i]) * grow - a.lower(i) * b.lower(i))
                    .max(0.0)
            },
        )
    }

    fn add_signed(&self, b: &Self, sign: f64, u: Units) -> Self {
        let elem = u.elem.max(F64_UNIT);
        self.zip(
            b,
            |x, y| x + sign * y,
            |a, b, i| {
                let s = a.e[i] + b.e[i];
                s + elem * ((a.v[i] + sign * b.v[i]).abs() + s)
            },
        )
    }

    pub fn add(&self, b: &Self, u: Units) -> Self {
        self.add_signed(b, 1.0, u)
    }

    pub fn sub(&self, b: &Self, u: Units) -> Self {
        self.add_signed(b, -1.0, u)
    }

    /// `-self`: exact.
    pub fn neg(&self) -> Self {
        let mut out = self.clone();
        out.v.iter_mut().for_each(|x| *x = -*x);
        out
    }

    /// `exp(self)`.
    pub fn exp(&self, u: Units) -> Self {
        let rel = 1.0 + u.exp.max(F64_UNIT);
        let mut out = self.clone();
        for i in 0..self.v.len() {
            let (v, e) = (self.v[i], self.e[i]);
            out.v[i] = v.exp();
            out.e[i] = ((v + e).exp() * rel - (v - e).exp()).max(0.0);
        }
        out
    }

    /// Exact zeros where `keep(r, c)` is false.
    pub fn keep(&self, keep: impl Fn(usize, usize) -> bool) -> Self {
        let mut out = self.clone();
        for r in 0..self.rows {
            for c in 0..self.cols {
                if !keep(r, c) {
                    let i = out.at(r, c);
                    out.v[i] = 0.0;
                    out.e[i] = 0.0;
                }
            }
        }
        out
    }

    /// Each row scaled by `col[r]` (`col` `[rows, 1]`).
    pub fn scale_rows(&self, col: &Self, u: Units) -> Self {
        assert_eq!((col.rows, col.cols), (self.rows, 1));
        let wide = Self {
            rows: self.rows,
            cols: self.cols,
            v: (0..self.v.len()).map(|i| col.v[i / self.cols]).collect(),
            e: (0..self.v.len()).map(|i| col.e[i / self.cols]).collect(),
        };
        self.mul(&wide, u)
    }

    /// Rows `from .. from + n`.
    pub fn rows_of(&self, from: usize, n: usize) -> Self {
        let (a, b) = (from * self.cols, (from + n) * self.cols);
        Self {
            rows: n,
            cols: self.cols,
            v: self.v[a..b].to_vec(),
            e: self.e[a..b].to_vec(),
        }
    }

    /// The `[rows, cols]` block at `[r0, c0]`.
    pub fn block(&self, [r0, c0]: [usize; 2], [rows, cols]: [usize; 2]) -> Self {
        let mut out = Self::zeros(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                let (a, b) = (self.at(r0 + r, c0 + c), out.at(r, c));
                out.v[b] = self.v[a];
                out.e[b] = self.e[a];
            }
        }
        out
    }

    /// `[[a, b], [c, d]]`, the blocks' shapes agreeing.
    fn quad([a, b, c, d]: [&Self; 4]) -> Self {
        assert!(a.rows == b.rows && c.rows == d.rows && a.cols == c.cols && b.cols == d.cols);
        let mut out = Self::zeros(a.rows + c.rows, a.cols + b.cols);
        for (x, [r0, c0]) in [
            (a, [0, 0]),
            (b, [0, a.cols]),
            (c, [a.rows, 0]),
            (d, [a.rows, a.cols]),
        ] {
            for r in 0..x.rows {
                for col in 0..x.cols {
                    let (i, o) = (x.at(r, col), out.at(r0 + r, c0 + col));
                    out.v[o] = x.v[i];
                    out.e[o] = x.e[i];
                }
            }
        }
        out
    }

    /// The largest `|self - other|` over the bound `2 e` (both evaluations of the same value:
    /// at most 1 where the bound holds), and the element where it is reached.
    pub fn worst_against(&self, other: &[f64]) -> (f64, usize) {
        assert_eq!(other.len(), self.v.len());
        let mut worst = (0.0f64, 0);
        for (i, (&x, &y)) in self.v.iter().zip(other).enumerate() {
            let d = (x - y).abs();
            let r = if d == 0.0 { 0.0 } else { d / (2.0 * self.e[i]) };
            if r > worst.0 {
                worst = (r, i);
            }
        }
        worst
    }
}

/// The largest diagonal block `qwen35::delta_rule_chunkwise`'s inverse takes by its power
/// product (`qwen35::POWER_BLOCK`, restated for the bound).
pub const POWER_BLOCK: usize = 16;

/// `(I + A)^-1` of a strictly lower triangular `a` (`[c, c]`), step for step as
/// `qwen35::unit_lower_inverse` computes it: up to `leaf` rows the power product
/// `(I + N)(I + N^2)...` of `N = -A` (`doublings_less` doubling steps fewer than it needs: the
/// negative control), larger blocks split in two and merged as `[[T11, 0], [-T22 A21 T11, T22]]`.
pub fn unit_lower_inverse(a: &Bounded, leaf: usize, doublings_less: usize, u: Units) -> Bounded {
    let c = a.rows;
    if c > leaf {
        let half = (c / 2).div_ceil(leaf) * leaf;
        let t11 = unit_lower_inverse(&a.block([0, 0], [half, half]), leaf, doublings_less, u);
        let t22 = unit_lower_inverse(
            &a.block([half, half], [c - half, c - half]),
            leaf,
            doublings_less,
            u,
        );
        let a21 = a.block([half, 0], [c - half, half]);
        let t21 = t22.matmul(&a21.matmul(&t11, u), u).neg();
        let zeros = Bounded::zeros(half, c - half);
        return Bounded::quad([&t11, &zeros, &t21, &t22]);
    }
    let neg = a.neg();
    let eye = Bounded::exact(
        c,
        c,
        (0..c * c)
            .map(|x| if x / c == x % c { 1.0 } else { 0.0 })
            .collect(),
    );
    let mut inverse = eye.add(&neg, u);
    let mut power = neg;
    let mut reach = 2;
    let mut steps = 0;
    let mut needed = 0;
    {
        let mut r = 2;
        while r < c {
            needed += 1;
            r *= 2;
        }
    }
    while reach < c && steps + doublings_less < needed {
        power = power.matmul(&power, u);
        inverse = inverse.add(&inverse.matmul(&power, u), u);
        reach *= 2;
        steps += 1;
    }
    inverse
}

/// One value head's chunkwise rule with `T`'s power products on blocks of up to [`POWER_BLOCK`]
/// rows ([`chunkwise_head_with`]): `s` `[kd, vd]`, `q`, `k` `[t, kd]` (its key head's), `v`
/// `[t, vd]`, `g`, `beta` `[t, 1]` (the log decay and write strength), blocks of `block` rows,
/// `doublings_less` doubling steps fewer than the block needs (0; more is the negative control).
/// The outputs `[t, vd]` and the state after.
#[allow(clippy::too_many_arguments)]
pub fn chunkwise_head(
    s: &Bounded,
    q: &Bounded,
    k: &Bounded,
    v: &Bounded,
    g: &Bounded,
    beta: &Bounded,
    block: usize,
    doublings_less: usize,
    u: Units,
) -> (Bounded, Bounded) {
    chunkwise_head_with(s, q, k, v, g, beta, block, POWER_BLOCK, doublings_less, u)
}

/// [`chunkwise_head`] with `T`'s power products on blocks of up to `leaf` rows
/// ([`unit_lower_inverse`]).
#[allow(clippy::too_many_arguments)]
pub fn chunkwise_head_with(
    s: &Bounded,
    q: &Bounded,
    k: &Bounded,
    v: &Bounded,
    g: &Bounded,
    beta: &Bounded,
    block: usize,
    leaf: usize,
    doublings_less: usize,
    u: Units,
) -> (Bounded, Bounded) {
    let t = q.rows;
    let mut s = s.clone();
    let mut outs: Vec<Bounded> = Vec::new();
    for start in (0..t).step_by(block) {
        let c = block.min(t - start);
        let (qb, kb, vb) = (
            q.rows_of(start, c),
            k.rows_of(start, c),
            v.rows_of(start, c),
        );
        let (gb, bb) = (g.rows_of(start, c), beta.rows_of(start, c));
        // The running sum, one rounding an addition.
        let mut big_g = Bounded::zeros(c, 1);
        for i in 0..c {
            let prev = if i == 0 {
                Bounded::zeros(1, 1)
            } else {
                big_g.rows_of(i - 1, 1)
            };
            let next = prev.add(&gb.rows_of(i, 1), u);
            big_g.v[i] = next.v[0];
            big_g.e[i] = next.e[0];
        }
        // `G_i - G_j` `[c, c]`.
        let rows = Bounded {
            rows: c,
            cols: c,
            v: (0..c * c).map(|x| big_g.v[x / c]).collect(),
            e: (0..c * c).map(|x| big_g.e[x / c]).collect(),
        };
        let cols = Bounded {
            rows: c,
            cols: c,
            v: (0..c * c).map(|x| big_g.v[x % c]).collect(),
            e: (0..c * c).map(|x| big_g.e[x % c]).collect(),
        };
        let diff = rows.sub(&cols, u);
        let strict = diff.keep(|i, j| i > j).exp(u).keep(|i, j| i > j);
        let lower = diff.keep(|i, j| i >= j).exp(u).keep(|i, j| i >= j);
        let kt = kb.t();
        let kbeta = kb.scale_rows(&bb, u);
        let inverse = unit_lower_inverse(
            &kbeta.matmul(&kt, u).mul(&strict, u),
            leaf,
            doublings_less,
            u,
        );
        let grow = big_g.exp(u);
        let w = inverse.matmul(&kbeta.scale_rows(&grow, u), u);
        let up = inverse.matmul(&vb.scale_rows(&bb, u), u);
        let fresh = up.sub(&w.matmul(&s, u), u);
        let attn = qb.matmul(&kt, u).mul(&lower, u);
        outs.push(
            qb.scale_rows(&grow, u)
                .matmul(&s, u)
                .add(&attn.matmul(&fresh, u), u),
        );
        let last = big_g.rows_of(c - 1, 1);
        let carry = last.exp(u);
        let lasts = Bounded {
            rows: c,
            cols: 1,
            v: vec![last.v[0]; c],
            e: vec![last.e[0]; c],
        };
        let tail = lasts.sub(&big_g, u).exp(u);
        let wide = Bounded {
            rows: s.rows,
            cols: s.cols,
            v: vec![carry.v[0]; s.v.len()],
            e: vec![carry.e[0]; s.v.len()],
        };
        s = s
            .mul(&wide, u)
            .add(&kb.scale_rows(&tail, u).t().matmul(&fresh, u), u);
    }
    let out = Bounded {
        rows: t,
        cols: s.cols,
        v: outs.iter().flat_map(|o| o.v.iter().copied()).collect(),
        e: outs.iter().flat_map(|o| o.e.iter().copied()).collect(),
    };
    (out, s)
}

/// The units of the fused chunkwise op's parts (`burn_tt::delta_wy`), apart so each part's share
/// of the bound can be told (the others [`Units::F64`]).
#[derive(Clone, Copy, Debug)]
pub struct WyUnits {
    /// `A = (beta K) K^T`'s product.
    pub a: Units,
    /// `P = Q K^T`'s product.
    pub p: Units,
    /// The recurrence's four products.
    pub rec: Units,
    /// Element-wise operations and `exp`.
    pub elem: Units,
    /// One `SFPMAD` of the solve: its product's and its sum's relative rounding, each.
    pub solve: f64,
}

impl WyUnits {
    /// The card: every product the Matrix Unit's ([`Units::CARD_HIFI4`]), the solve `SFPMAD`'s
    /// (the product kept to four bits past FP32's, the sum rounded once: `2^-23` covers each).
    pub const CARD: WyUnits = WyUnits {
        a: Units::CARD_HIFI4,
        p: Units::CARD_HIFI4,
        rec: Units::CARD_HIFI4,
        elem: Units::CARD_HIFI4,
        solve: f32::EPSILON as f64,
    };

    /// No error anywhere but f64's own.
    pub const F64: WyUnits = WyUnits {
        a: Units::F64,
        p: Units::F64,
        rec: Units::F64,
        elem: Units::F64,
        solve: 0.0,
    };
}

impl Units {
    /// An f64 evaluation (every bound is at least f64's unit).
    pub const F64: Units = Units {
        input: 0.0,
        acc: 0.0,
        elem: 0.0,
        exp: 0.0,
        term: 0.0,
    };

    /// A product summed on the SFPU, one `SFPMAD` a term, operands F32 as they are.
    pub const CARD_SFPU: Units = Units {
        input: 0.0,
        acc: 2.0 * f32::EPSILON as f64,
        elem: f32::EPSILON as f64,
        exp: 1.3e-7,
        term: 0.0,
    };

    /// What a product's error is at most, relative to the sum of its `k` terms' magnitudes.
    fn product(&self, k: usize) -> f64 {
        (1.0 + self.input.max(F64_UNIT)).powi(2)
            * (1.0 + gamma(k, self.acc.max(F64_UNIT)))
            * (1.0 + self.term)
            - 1.0
    }
}

/// What flushes to zero lose at most in an element of the op's results, over the largest
/// magnitude it handles: a subnormal operand read as zero loses `2^-126` of the factor beside
/// it, a subnormal result `2^-126`, and an element sums at most 160 terms (`Qg S + P V'` of a
/// 128-row state), `160 2^-126 < 1.9e-36`. See [`flushed`].
const FLUSH: f64 = 1.0e-35;

/// [`FLUSH`] of operands up to the largest of `uppers`.
fn flushed(uppers: &[&[f64]]) -> f64 {
    let largest = uppers.iter().flat_map(|u| u.iter().copied());
    FLUSH * (1.0 + largest.fold(0f64, f64::max))
}

/// `a b` of row-major `a` `[r, k]` and `b` `[k, c]`.
fn product(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let (r, c) = (a.len() / k, b.len() / k);
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..k {
            let x = a[i * k + j];
            if x != 0.0 {
                for (o, y) in out[i * c..(i + 1) * c].iter_mut().zip(&b[j * c..]) {
                    *o += x * y;
                }
            }
        }
    }
    out
}

fn abs(a: &[f64]) -> Vec<f64> {
    a.iter().map(|x| x.abs()).collect()
}

fn sum2(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `(I + a)^-1` of a strictly lower `a` (`[c, c]`) in f64 by forward substitution.
fn unit_lower_inverse_f64(a: &[f64], c: usize) -> Vec<f64> {
    let mut t = vec![0.0; c * c];
    for i in 0..c {
        t[i * c + i] = 1.0;
        for j in 0..i {
            let x = a[i * c + j];
            for m in 0..=j {
                t[i * c + m] -= x * t[j * c + m];
            }
        }
    }
    t
}

/// The fixed point of `e = |T| (rhs + coef (upper + e))`, `T` unit lower and `coef` strictly
/// lower triangular (`[c, c]`), so row `i` of `e` needs earlier rows' alone: row by row.
fn solve_error(t: &[f64], rhs: &[f64], coef: &[f64], upper: &[f64], c: usize) -> Vec<f64> {
    let w = rhs.len() / c;
    let (mut e, mut load) = (vec![0.0; rhs.len()], rhs.to_vec());
    for i in 0..c {
        for j in 0..i {
            for x in 0..w {
                load[i * w + x] += coef[i * c + j] * (upper[j * w + x] + e[j * w + x]);
            }
        }
        for j in 0..=i {
            for x in 0..w {
                e[i * w + x] += t[i * c + j].abs() * load[j * w + x];
            }
        }
    }
    e
}

/// What the fused op solves `(I + A) Y = X` to (`tt_kernels::sfpu::solve`) with its bound, `a`
/// strictly lower. The computed `Y'` solves `(I + A + D) Y' = X + R` exactly, its row `i` being
/// `x_i` less its terms by one `SFPMAD` each: `|D_ij| <= e_A + gamma_33 |A_ij|`, `|R_i| <= e_X +
/// gamma_32 |x_i|` (two roundings of `unit` the first term's, one more each after). So `Y' - Y =
/// T (R - D Y')`, `T` the exact inverse, whose own size is the growth: for alike keys
/// `(I + A)^-1` is small where `(I - |A|)^-1`, a running bound's, grows as `1.9^32`.
pub fn unit_lower_solve(a: &Bounded, x: &Bounded, unit: f64) -> Bounded {
    let c = a.rows;
    let t = unit_lower_inverse_f64(&a.v, c);
    let v = product(&t, &x.v, c);
    let g = gamma(c + 1, unit.max(F64_UNIT));
    let coef: Vec<f64> = (0..c * c).map(|i| a.e[i] + g * a.upper(i)).collect();
    let up = abs(&v);
    let solved = |flush: f64| {
        let rhs: Vec<f64> = (0..x.v.len())
            .map(|i| x.e[i] + g * x.upper(i) + flush)
            .collect();
        solve_error(&t, &rhs, &coef, &up, c)
    };
    // What a flush loses is of `Y'`, which is within `e` of `v`.
    let first = sum2(&up, &solved(flushed(&[&up])));
    let e = solved(2.0 * flushed(&[&first]));
    Bounded {
        rows: c,
        cols: x.cols,
        v,
        e,
    }
}

/// One block's operands of the fused op, one value head: `a` `[c, c]` strictly lower, `rw`, `qg`
/// `[c, kd]`, `ru` `[c, vd]`, `p` `[c, c]`, `kdt` `[kd, c]`, `gamma` `[1, 1]`.
#[derive(Clone, Debug)]
pub struct WyOperands {
    pub a: Bounded,
    pub rw: Bounded,
    pub ru: Bounded,
    pub qg: Bounded,
    pub p: Bounded,
    pub kdt: Bounded,
    pub gamma: Bounded,
}

/// The fused op's operands of one block (`qwen35::delta_wy_wide`, step for step) from its rows of
/// `q`, `k`, `v`, `g` and `beta`, with their errors.
pub fn wy_operands(
    q: &Bounded,
    k: &Bounded,
    v: &Bounded,
    g: &Bounded,
    beta: &Bounded,
    u: &WyUnits,
) -> WyOperands {
    let c = q.rows;
    let mut big_g = Bounded::zeros(c, 1);
    for i in 0..c {
        let here = g.rows_of(i, 1);
        let next = if i == 0 {
            here
        } else {
            big_g.rows_of(i - 1, 1).add(&here, u.elem)
        };
        big_g.v[i] = next.v[0];
        big_g.e[i] = next.e[0];
    }
    let spread = |by_row: bool| {
        let at = |x: usize| if by_row { x / c } else { x % c };
        Bounded {
            rows: c,
            cols: c,
            v: (0..c * c).map(|x| big_g.v[at(x)]).collect(),
            e: (0..c * c).map(|x| big_g.e[at(x)]).collect(),
        }
    };
    let diff = spread(true).sub(&spread(false), u.elem);
    let strict = diff.keep(|i, j| i > j).exp(u.elem).keep(|i, j| i > j);
    let lower = diff.keep(|i, j| i >= j).exp(u.elem).keep(|i, j| i >= j);
    let kt = k.t();
    let kbeta = k.scale_rows(beta, u.elem);
    let grow = big_g.exp(u.elem);
    let last = big_g.rows_of(c - 1, 1);
    let lasts = Bounded {
        rows: c,
        cols: 1,
        v: vec![last.v[0]; c],
        e: vec![last.e[0]; c],
    };
    let tail = lasts.sub(&big_g, u.elem).exp(u.elem);
    WyOperands {
        a: kbeta.matmul(&kt, u.a).mul(&strict, u.elem),
        rw: kbeta.scale_rows(&grow, u.elem),
        ru: v.scale_rows(beta, u.elem),
        qg: q.scale_rows(&grow, u.elem),
        p: q.matmul(&kt, u.p).mul(&lower, u.elem),
        kdt: k.scale_rows(&tail, u.elem).t(),
        gamma: last.exp(u.elem),
    }
}

/// The fused op's state of one value head and what it may be off by. Each block adds a local
/// error, and a later block carries it by the block's own exact linear map `Phi = gamma I - Kd^T
/// W`; the maps' product is taken before its magnitudes, so the bound grows across blocks as the
/// rule itself does (it contracts: `Phi` is a product of `exp(g)(I - beta k k^T)`), not as a chain
/// of absolute values.
#[derive(Clone, Debug)]
pub struct WyState {
    kd: usize,
    vd: usize,
    v: Vec<f64>,
    /// Each earlier block's local error and the product of the maps of the blocks since.
    local: Vec<(Vec<f64>, Vec<f64>)>,
}

impl WyState {
    /// An exact state `[kd, vd]`.
    pub fn exact(s: &Bounded) -> Self {
        assert!(s.e.iter().all(|&e| e == 0.0), "an exact state");
        Self {
            kd: s.rows,
            vd: s.cols,
            v: s.v.clone(),
            local: Vec::new(),
        }
    }

    /// `|m (S' - S)|`'s bound for an `m` `[r, kd]` (`None`: the identity).
    fn carried(&self, m: Option<&[f64]>) -> Vec<f64> {
        let rows = m.map_or(self.kd, |m| m.len() / self.kd);
        let mut e = vec![0.0; rows * self.vd];
        for (map, local) in &self.local {
            let map = match m {
                Some(m) => abs(&product(m, map, self.kd)),
                None => abs(map),
            };
            e = sum2(&e, &product(&map, local, self.kd));
        }
        e
    }

    pub fn bounded(&self) -> Bounded {
        Bounded {
            rows: self.kd,
            cols: self.vd,
            v: self.v.clone(),
            e: self.carried(None),
        }
    }

    /// One block of the fused op: its outputs `[c, vd]` with their bound, the state moved on.
    ///
    /// With `S'` the computed state, `W'`, `U'` the computed solves (`(I + A')[W' | U'] = [Rw' |
    /// Ru'] + rho`, [`unit_lower_solve`]), `X0 = T (Ru - Rw S')` and `X' = U' - W' S'`:
    /// - `X' - X0 = T (e_Ru + e_Rw S' + rho_u + rho_w S' - e_A X')`: the solve's and `A`'s errors
    ///   act on `V'`, a residual, not on `W` and `U` apart;
    /// - the op's `V'` is `X'` with its product's and difference's roundings; its distance from
    ///   `X0` is the local error `l`, and `X0 = V'_exact - W (S' - S)`;
    /// - the outputs are off by `(Qg - P W)(S' - S) + P l + e_Qg S' + e_P V'` and the fused
    ///   product's rounding, the state by `Phi (S' - S) + Kd^T l + e_Kd V' + e_gamma S'` and its
    ///   product's and two element-wise operations'.
    pub fn block(&mut self, x: &WyOperands, u: &WyUnits) -> Bounded {
        let (c, kd, vd) = (x.a.rows, self.kd, self.vd);
        let upper = |b: &Bounded| (0..b.v.len()).map(|i| b.upper(i)).collect::<Vec<_>>();
        let elem = u.elem.elem.max(F64_UNIT);
        let t = unit_lower_inverse_f64(&x.a.v, c);
        let w = unit_lower_solve(&x.a, &x.rw, u.solve);
        let s_up = sum2(&abs(&self.v), &self.carried(None));
        // `X0`'s value at the exact state, and its largest at the computed one.
        let rws = product(&x.rw.v, &self.v, kd);
        let rhs: Vec<f64> = x.ru.v.iter().zip(&rws).map(|(a, b)| a - b).collect();
        let fresh = product(&t, &rhs, c);
        let fresh_up = sum2(&abs(&fresh), &self.carried(Some(&w.v)));
        // `rho_w S'` and `rho_u`: the solves' backward errors, `A`'s own part apart (on `X'`).
        let g = gamma(c + 1, u.solve.max(F64_UNIT));
        let a_up = upper(&x.a);
        let w_up = upper(&w);
        let u_hat = unit_lower_solve(&x.a, &x.ru, u.solve);
        let rho = |r: &Bounded, y: &[f64]| -> Vec<f64> {
            let flush = flushed(&[y, &upper(r)]);
            product(&a_up, y, c)
                .iter()
                .enumerate()
                .map(|(i, ay)| r.e[i] + g * (r.upper(i) + ay) + flush)
                .collect()
        };
        let load = sum2(
            &rho(&x.ru, &upper(&u_hat)),
            &product(&rho(&x.rw, &w_up), &s_up, kd),
        );
        let mut local = solve_error(&t, &load, &x.a.e, &fresh_up, c);
        let ws = product(&w_up, &s_up, kd);
        let rec = u.rec.product(kd);
        let flush = flushed(&[
            &s_up,
            &fresh_up,
            &w_up,
            &upper(&x.qg),
            &upper(&x.p),
            &upper(&x.kdt),
        ]);
        for i in 0..c * vd {
            let m = rec * ws[i] + flush;
            local[i] += m + elem * (fresh_up[i] + local[i] + m);
        }
        let v_up = sum2(&fresh_up, &local);
        // The outputs.
        let pw = product(&x.p.v, &w.v, c);
        let psi: Vec<f64> = x.qg.v.iter().zip(&pw).map(|(a, b)| a - b).collect();
        let mut oe = self.carried(Some(&psi));
        let fused = u.rec.product(kd + c);
        for part in [
            product(&abs(&x.p.v), &local, c),
            product(&x.qg.e, &s_up, kd),
            product(&x.p.e, &v_up, c),
            product(&upper(&x.qg), &s_up, kd)
                .iter()
                .zip(product(&upper(&x.p), &v_up, c))
                .map(|(a, b)| fused * (a + b) + flush)
                .collect(),
        ] {
            oe = sum2(&oe, &part);
        }
        let out = Bounded {
            rows: c,
            cols: vd,
            v: sum2(&product(&x.qg.v, &self.v, kd), &product(&x.p.v, &fresh, c)),
            e: oe,
        };
        // The state.
        let gamma_v = x.gamma.v[0];
        let gamma_up = x.gamma.upper(0);
        let kw = product(&x.kdt.v, &w.v, c);
        let phi: Vec<f64> = (0..kd * kd)
            .map(|i| if i / kd == i % kd { gamma_v } else { 0.0 } - kw[i])
            .collect();
        let grown = product(&upper(&x.kdt), &v_up, c);
        let kept = product(&abs(&x.kdt.v), &local, c);
        let off = product(&x.kdt.e, &v_up, c);
        let outer = u.rec.product(c);
        let new: Vec<f64> = (0..kd * vd)
            .map(|i| {
                let decayed = gamma_up * s_up[i];
                let sum = decayed * (1.0 + elem) + grown[i] * (1.0 + outer);
                kept[i]
                    + off[i]
                    + x.gamma.e[0] * s_up[i]
                    + elem * decayed
                    + outer * grown[i]
                    + elem * sum
                    + flush
            })
            .collect();
        let decayed: Vec<f64> = self.v.iter().map(|s| gamma_v * s).collect();
        self.v = sum2(&decayed, &product(&x.kdt.v, &fresh, c));
        for (map, _) in &mut self.local {
            *map = product(&phi, map, kd);
        }
        let eye = (0..kd * kd)
            .map(|i| f64::from(u8::from(i / kd == i % kd)))
            .collect();
        self.local.push((eye, new));
        out
    }
}

/// One value head of the fused chunkwise rule (`qwen35::delta_wy_wide` then `burn_tt::delta_wy`)
/// over blocks of `block` rows (the last padded with rows of 0, as the card's are): the outputs
/// `[t, vd]` and the state after, with their bounds. Shapes as [`chunkwise_head`]'s.
#[allow(clippy::too_many_arguments)]
pub fn wy_head(
    s: &Bounded,
    q: &Bounded,
    k: &Bounded,
    v: &Bounded,
    g: &Bounded,
    beta: &Bounded,
    block: usize,
    u: &WyUnits,
) -> (Bounded, Bounded) {
    let t = q.rows;
    let mut st = WyState::exact(s);
    let (mut ov, mut oe) = (Vec::new(), Vec::new());
    for start in (0..t).step_by(block) {
        let c = block.min(t - start);
        let rows = |x: &Bounded| {
            let mut b = x.rows_of(start, c);
            b.rows = block;
            b.v.resize(block * x.cols, 0.0);
            b.e.resize(block * x.cols, 0.0);
            b
        };
        let x = wy_operands(&rows(q), &rows(k), &rows(v), &rows(g), &rows(beta), u);
        let out = st.block(&x, u);
        ov.extend_from_slice(&out.v[..c * s.cols]);
        oe.extend_from_slice(&out.e[..c * s.cols]);
    }
    let out = Bounded {
        rows: t,
        cols: s.cols,
        v: ov,
        e: oe,
    };
    (out, st.bounded())
}

/// The token-at-a-time rule in f64 for one value head (the exact value to f64's rounding, a
/// cross-check of [`chunkwise_head`]'s): the outputs `[t, vd]` and the state after.
#[allow(clippy::too_many_arguments)]
pub fn sequential_head(
    s: &[f64],
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g: &[f64],
    beta: &[f64],
    kd: usize,
    vd: usize,
) -> (Vec<f64>, Vec<f64>) {
    let t = g.len();
    let mut s = s.to_vec();
    let mut out = vec![0.0; t * vd];
    for i in 0..t {
        let decay = g[i].exp();
        s.iter_mut().for_each(|x| *x *= decay);
        let ki = &k[i * kd..(i + 1) * kd];
        let qi = &q[i * kd..(i + 1) * kd];
        for c in 0..vd {
            let predicted: f64 = (0..kd).map(|r| ki[r] * s[r * vd + c]).sum();
            let delta = (v[i * vd + c] - predicted) * beta[i];
            for r in 0..kd {
                s[r * vd + c] += ki[r] * delta;
            }
        }
        for c in 0..vd {
            out[i * vd + c] = (0..kd).map(|r| qi[r] * s[r * vd + c]).sum();
        }
    }
    (out, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                f64::from((lo + (hi - lo) * ((x >> 40) as f64 / (1u64 << 24) as f64)) as f32)
            })
            .collect()
    }

    fn unit_rows(mut v: Vec<f64>, w: usize) -> Vec<f64> {
        for r in v.chunks_mut(w) {
            let n = r.iter().map(|x| x * x).sum::<f64>().sqrt();
            r.iter_mut().for_each(|x| *x = f64::from((*x / n) as f32));
        }
        v
    }

    /// [`wy_head`] in f64 is the token-at-a-time rule (to f64's rounding), alike keys, padding, a
    /// row whose decay underflows and one that does not decay among them.
    #[test]
    fn the_fused_form_is_the_token_rule_in_f64() {
        let (t, kd, vd) = (70, 32, 16);
        for mix in [0.0, 0.95] {
            let shared = uniform(1, kd, -1.0, 1.0);
            let k = uniform(2, t * kd, -1.0, 1.0)
                .iter()
                .enumerate()
                .map(|(i, x)| (1.0 - mix) * x + mix * shared[i % kd])
                .collect();
            let (k, q) = (
                unit_rows(k, kd),
                unit_rows(uniform(3, t * kd, -1.0, 1.0), kd),
            );
            let (v, s) = (
                uniform(4, t * vd, -1.0, 1.0),
                uniform(5, kd * vd, -0.3, 0.3),
            );
            let (mut g, beta) = (uniform(6, t, -0.1, 0.0), uniform(7, t, 0.9, 1.0));
            (g[3], g[4]) = (-200.0, 0.0);
            let b = |r, c, v: &Vec<f64>| Bounded::exact(r, c, v.clone());
            let (o, st) = wy_head(
                &b(kd, vd, &s),
                &b(t, kd, &q),
                &b(t, kd, &k),
                &b(t, vd, &v),
                &b(t, 1, &g),
                &b(t, 1, &beta),
                32,
                &WyUnits::F64,
            );
            let (wo, ws) = sequential_head(&s, &q, &k, &v, &g, &beta, kd, vd);
            let off =
                |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(off(&o.v, &wo) < 1e-12, "{} {}", mix, off(&o.v, &wo));
            assert!(off(&st.v, &ws) < 1e-12, "{} {}", mix, off(&st.v, &ws));
        }
    }
}
