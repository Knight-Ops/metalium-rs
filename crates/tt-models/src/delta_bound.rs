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
