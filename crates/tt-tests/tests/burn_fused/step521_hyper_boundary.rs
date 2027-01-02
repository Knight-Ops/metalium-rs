//! A hyper-connection's boundary of a few rows as one op (`Session::hyper_boundary`).
//!
//! - Each result is within a bound of its formula, computed on the host in F64 ([`Near`]). What is off one
//!   way is added up as it is: a rounding for each operation and each SFPU function's own stated bound.
//!   A product's thousands of cuts and roundings (`tt_tests::matrix_unit`'s rules) are bounded each and go
//!   either way, so their sum is held to Hoeffding's bound: added up as if all went one way, they hid sums
//!   sent astray.
//! - Packed and F32 weights, by column and interleaved; one, a few and sixteen rows; two shapes.
//! - A boundary on the last one's results, whose padding holds anything, gives the bits of one on the same
//!   rows padded with zeros: no result reads padding.
//! - A second run on the same operands builds no program and gives the same bits, and so does a trace's
//!   replay after another op has had the units.
//! - Negative controls: a part left out of the second round, and sums sent 16 bytes past their slots,
//!   both leave the bound.
//! - Shapes it does not take are `None`, and those that are no boundary an error.
//! - `HyperConnection::write_and_read` on `Tt` is this op under the performance contract, eager and
//!   replayed on other inputs, and today's ops under the reference's; where the weights are not stored
//!   alike the stream composes it, within the same bound.

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::hyper_fused::{probe_boundary_drop_part, ReadWeights, Streams};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Layout, TensorError};
use tt_models::qwen4::hyper::HyperConnection;
use tt_tests::compare::bits;
use tt_tests::kept::runs_again;

/// A rounding of any one SFPU operation, twice the nearest's: some of them round otherwise.
const E: f64 = 1.0 / 8_388_608.0;
/// What F32 loses of itself as it enters `Src`: all but ten mantissa bits.
const TF32: f64 = 1.0 / 1024.0;

#[derive(Clone, Copy, Debug)]
struct Shape {
    rows: usize,
    streams: usize,
    hidden: usize,
    low: usize,
    format: TileFormat,
    layout: Layout,
}

/// The operands on the host: the weights' values are ones every format here holds.
struct Host {
    of: Shape,
    x: Vec<f32>,
    y: Vec<f32>,
    w: Vec<f32>,
    scale: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    inject: Vec<f32>,
}

const EPS: f32 = 1e-6;

/// Values in `(-1, 1)` times `by`, sixty-fourths before that.
fn values(seed: u64, n: usize, by: f32) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) % 127) as f32 / 64.0 - 63.0 / 64.0
    };
    (0..n).map(|_| next() * by).collect()
}

impl Host {
    fn new(of: Shape, seed: u64) -> Self {
        let (rows, width) = (of.rows, of.streams * of.hidden);
        let uneven = |seed, n, by: f32| -> Vec<f32> {
            let fine = values(seed + 50, n, 0.01);
            let coarse = values(seed, n, by);
            coarse.iter().zip(&fine).map(|(a, b)| a + b).collect()
        };
        Host {
            of,
            x: uneven(seed, rows * width, 2.0),
            y: uneven(seed + 1, rows * of.hidden, 1.5),
            w: uneven(seed + 2, rows * of.streams, 1.0),
            scale: uneven(seed + 3, width, 0.25)
                .into_iter()
                .map(|v| v + 1.0)
                .collect(),
            down: values(seed + 4, width * of.low, 0.25),
            up: values(seed + 5, of.low * width, 0.25),
            inject: values(seed + 6, width * of.streams, 0.25),
        }
    }
}

/// A value, and how far the device's may be from it: `off` whatever the signs of its errors, and `spread`,
/// the root of the sum of squares of the largest each of many errors can be that go either way.
#[derive(Clone, Copy, Debug, Default)]
struct Near {
    v: f64,
    off: f64,
    spread: f64,
}

/// A sum of independent errors of mean zero, each at most `c_i`, is past `t` times the root of the sum of
/// `c_i^2` with a probability under `2 exp(-t^2 / 2)` (Hoeffding): 5e-11 at seven.
const SPREADS: f64 = 7.0;

impl Near {
    fn exact(v: f32) -> Self {
        Near {
            v: f64::from(v),
            ..Near::default()
        }
    }

    fn bound(self) -> f64 {
        self.off + SPREADS * self.spread
    }

    /// The largest its magnitude may be.
    fn most(self) -> f64 {
        self.v.abs() + self.bound()
    }

    /// One more operation's rounding.
    fn rounded(self) -> Self {
        Near {
            off: self.off + E * self.most(),
            ..self
        }
    }

    /// The sum with errors that have nothing to do with each other, not rounded.
    fn with(self, b: Near) -> Self {
        Near {
            v: self.v + b.v,
            off: self.off + b.off,
            spread: self.spread.hypot(b.spread),
        }
    }

    fn plus(self, b: Near) -> Self {
        self.with(b).rounded()
    }

    /// The product, and both errors' own product as if it went one way.
    fn times(self, b: Near) -> Self {
        Near {
            v: self.v * b.v,
            off: self.off * b.v.abs() + b.off * self.v.abs() + self.bound() * b.bound(),
            spread: (self.spread * b.v).hypot(b.spread * self.v),
        }
        .rounded()
    }

    /// `f` of it, whose slope is `slope` here and changes by `bend` at most a unit: what the errors make
    /// of that goes one way.
    fn through(self, f: f64, slope: f64, bend: f64) -> Self {
        Near {
            v: f,
            off: self.off * slope.abs() + bend * self.bound().powi(2) / 2.0,
            spread: self.spread * slope.abs(),
        }
    }

    fn sigmoid(self) -> Self {
        let v = 1.0 / (1.0 + (-self.v).exp());
        // Its second derivative is a tenth at most (1 / (6 sqrt 3)). `SIGMOID_BOUND` = `EXP_BOUND` + 4
        // units of 2^-24.
        let mut of = self.through(v, v * (1.0 - v), 0.1);
        of.off += (1.3e-7 + 4.0 * E / 2.0) * v;
        of
    }
}

/// `2^(the exponent of x)`, zero of zero.
fn scale_of(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    x.abs().log2().floor().exp2()
}

/// `a . b` of a part, and the magnitudes it adds up. Its errors by the Matrix Unit's rules
/// (`tt_tests::matrix_unit`):
///
/// - `a` enters `Src` cut to ten mantissa bits: a cut of `0..2^-10` of it is half that always, which is
///   2^-11 of the result, and as much again either way a term.
/// - Each group of eight terms is rounded to `2^(largest exponent - 10)`, half that either way a term, in
///   the first of the phases; in the three others the exponents are 5, 7 and 12 less.
/// - Each of a face's two groups is added to `Dst` a phase, rounded once.
fn part_dot(a: &[Near], b: &[f32]) -> (Near, f64) {
    let (mut of, mut size, mut squares) = (Near::default(), 0.0, 0.0);
    let phases: f64 = [0, 5, 7, 12].map(|lower| 0.25f64.powi(lower)).iter().sum();
    for (a, b) in a.chunks(8).zip(b.chunks(8)) {
        let terms = || a.iter().zip(b.iter().map(|&b| f64::from(b)));
        // An exponent more: `a` on the device may be past the next power of two.
        let largest = terms().map(|(a, b)| 2.0 * scale_of(a.v) * scale_of(b));
        let quantum = largest.fold(0.0, f64::max) / 1024.0;
        squares += a.len() as f64 * (quantum / 2.0).powi(2) * phases;
        for (a, b) in terms() {
            of.v += a.v * b;
            of.off += a.off * b.abs();
            squares += (a.spread * b).powi(2) + (TF32 / 2.0 * a.v * b).powi(2);
            size += a.most() * b.abs();
        }
    }
    of.spread = squares.sqrt();
    let adds = (a.len() / 8 * 4) as f64;
    of.off += TF32 / 2.0 * of.v.abs();
    // No sum on the way is larger than all the magnitudes; each rounding goes either way.
    of.spread = of.spread.hypot(adds.sqrt() * E / 2.0 * size);
    (of, size)
}

/// `a . column j of b` (`[a.len(), cols]`) in `parts` parts added up by a hub, as the op makes it: each
/// part the same columns of every stream.
fn linked_dot(a: &[Near], b: &[f32], [j, cols]: [usize; 2], of: Shape, parts: usize) -> Near {
    let each = of.hidden / parts;
    let (mut sum, mut all) = (Near::default(), 0.0);
    for p in 0..parts {
        let ks = (0..of.streams).flat_map(|s| {
            let first = s * of.hidden + p * each;
            first..first + each
        });
        let (a, b): (Vec<Near>, Vec<f32>) = ks.map(|k| (a[k], b[k * cols + j])).unzip();
        let (part, size) = part_dot(&a, &b);
        sum = sum.with(part);
        all += size;
    }
    // An addition a part, none of a sum larger than all the magnitudes.
    let adds = (parts as f64).sqrt() * E * all;
    Near {
        spread: sum.spread.hypot(adds),
        ..sum
    }
}

/// `[x_next, mixed, w_next]` by the formula.
fn expected(h: &Host) -> [Vec<Near>; 3] {
    let of = h.of;
    let (width, parts) = (of.streams * of.hidden, (of.hidden / 32).min(32));
    let (mut all_next, mut all_mixed, mut all_w) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..of.rows {
        let row = |t: &[f32], n: usize, c: usize| Near::exact(t[r * n + c]);
        let next: Vec<Near> = (0..width)
            .map(|c| {
                let (s, c_in) = (c / of.hidden, c % of.hidden);
                let add = row(&h.y, of.hidden, c_in).times(row(&h.w, of.streams, s));
                row(&h.x, width, c).plus(add)
            })
            .collect();
        let mut xn = Vec::with_capacity(width);
        for (s, stream) in next.chunks(of.hidden).enumerate() {
            let squares = stream.iter().map(|&x| x.times(x));
            let sum = squares.fold(Near::default(), Near::with);
            // At most this many additions on the way to any one of them: a part's tiles, the parts, and a
            // row's 32 columns.
            let adds = (of.hidden / 32 + 32) as f64;
            let sum = Near {
                off: sum.off + adds * E * sum.most(),
                ..sum
            };
            let mean = sum
                .times(Near::exact(1.0 / of.hidden as f32))
                .plus(Near::exact(EPS));
            // The root and the reciprocal: half the mean's relative error, and an operation's few units
            // for each (`RSQRT_BOUND` is 4.1 of 2^-24, a reciprocal's an ulp).
            let v = 1.0 / mean.v.sqrt();
            let relative = mean.bound() / (mean.v - mean.bound()) / 2.0 + 8.0 * E;
            let inverse = Near {
                v,
                off: v * relative * 1.01,
                spread: 0.0,
            };
            for (c, &x) in stream.iter().enumerate() {
                let scale = Near::exact(h.scale[s * of.hidden + c]);
                xn.push(x.times(inverse).times(scale));
            }
        }
        let over = Near::exact(1.0 / of.streams as f32);
        let low: Vec<Near> = (0..of.low)
            .map(|j| {
                let m = linked_dot(&xn, &h.down, [j, of.low], of, parts).times(over);
                m.times(m.sigmoid())
            })
            .collect();
        let two = Near::exact(2.0);
        all_w.extend((0..of.streams).map(|j| {
            let m = linked_dot(&xn, &h.inject, [j, of.streams], of, parts).times(over);
            m.sigmoid().times(two)
        }));
        let gated: Vec<Near> = (0..width)
            .map(|c| {
                let column: Vec<f32> = (0..of.low).map(|k| h.up[k * width + c]).collect();
                part_dot(&low, &column).0.sigmoid().times(xn[c])
            })
            .collect();
        all_mixed.extend((0..of.hidden).map(|c| {
            let streams = (0..of.streams).map(|s| gated[s * of.hidden + c]);
            // Each addition's rounding is of a sum no larger than all the magnitudes.
            let size: f64 = streams.clone().map(Near::most).sum();
            let sum = streams.fold(Near::default(), Near::with);
            let off = sum.off + of.streams as f64 * E * size;
            Near { off, ..sum }.times(over)
        }));
        all_next.extend(next);
    }
    [all_next, all_mixed, all_w]
}

/// The operands on the card.
struct Card {
    of: Shape,
    /// `x`, `y`, `w`, `scale`, `down`, `up`, `inject`.
    t: [DramTensor; 7],
}

impl Card {
    fn new<T: tt_device::Transport>(s: &mut Session<T>, h: &Host) -> Self {
        let of = h.of;
        let width = of.streams * of.hidden;
        let mut weight = |data: &[f32], [rows, cols]: [usize; 2]| {
            let whole = s.upload(data, rows, cols).unwrap();
            let Some(format) = BfpFormat::of(of.format) else {
                return whole;
            };
            s.set_column_weights(of.layout == Layout::ByColumn).unwrap();
            let packed = s.store_bfp(&whole, format).unwrap();
            s.free(whole).unwrap();
            packed
        };
        let down = weight(&h.down, [width, of.low]);
        let up = weight(&h.up, [of.low, width]);
        let inject = weight(&h.inject, [width, of.streams]);
        let mut upload = |data: &[f32], rows, cols| s.upload(data, rows, cols).unwrap();
        let x = upload(&h.x, of.rows, width);
        let y = upload(&h.y, of.rows, of.hidden);
        let w = upload(&h.w, of.rows, of.streams);
        let scale = upload(&h.scale, 1, width);
        Card {
            of,
            t: [x, y, w, scale, down, up, inject],
        }
    }

    fn run<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<Option<[DramTensor; 3]>, TensorError> {
        let [x, y, w, scale, down, up, inject] = &self.t;
        let streams = Streams {
            x,
            y,
            w,
            count: self.of.streams,
        };
        let weights = ReadWeights {
            scale,
            eps: EPS,
            down,
            up,
            inject,
        };
        s.hyper_boundary(streams, weights, Fidelity::HiFi4)
    }

    fn results<T: tt_device::Transport>(&self, s: &mut Session<T>) -> [Vec<f32>; 3] {
        let made = self.run(s).unwrap().expect("a shape it takes");
        made.map(|t| s.download(&t).unwrap())
    }
}

/// A boundary of `card` traced, then replayed after one of `other`: the bits of `first`.
fn replays<T: tt_device::Transport>(
    s: &mut Session<T>,
    card: &Card,
    other: &Card,
    first: &[Vec<f32>; 3],
) {
    s.begin_trace().unwrap();
    let made = card.run(s).unwrap().unwrap();
    let trace = s.end_trace().unwrap();
    for turn in 0..3 {
        other.results(s);
        s.replay(trace).unwrap();
        let got = made.each_ref().map(|t| bits(&s.download(t).unwrap()));
        let want = first.each_ref().map(|t| bits(t));
        assert_eq!(got, want, "{:?}, replay {turn}", card.of);
    }
    s.release_trace(trace).unwrap();
}

/// A boundary that reads `card`'s results, on the card and sent again from the host: the same bits.
fn reads_no_padding<T: tt_device::Transport>(s: &mut Session<T>, card: &mut Card) {
    let results = card.run(s).unwrap().unwrap();
    let again = results.each_ref().map(|t| {
        let (rows, cols) = (t.rows, t.cols);
        let host = s.download(t).unwrap();
        s.upload(&host, rows, cols).unwrap()
    });
    let mut next = |[x, y, w]: [DramTensor; 3]| {
        for (slot, t) in card.t.iter_mut().zip([x, y, w]) {
            *slot = t;
        }
        card.results(s).map(|t| bits(&t))
    };
    let (padded, zeros) = (next(results), next(again));
    assert_eq!(padded, zeros, "{:?}: a result reads padding", card.of);
}

/// How many of each result's values leave their bound, and the largest part of a bound that one uses.
fn outside(got: &[Vec<f32>; 3], want: &[Vec<Near>; 3]) -> [(usize, f64); 3] {
    std::array::from_fn(|i| {
        assert_eq!(got[i].len(), want[i].len());
        let used = got[i].iter().zip(&want[i]).map(|(&g, w)| {
            let off = (f64::from(g) - w.v).abs();
            // A NaN is outside.
            if off <= w.bound() {
                off / w.bound().max(f64::MIN_POSITIVE)
            } else {
                f64::INFINITY
            }
        });
        let (out, inside): (Vec<f64>, Vec<f64>) = used.partition(|u| u.is_infinite());
        (out.len(), inside.into_iter().fold(0.0, f64::max))
    })
}

fn check<T: tt_device::Transport>(s: &mut Session<T>, of: Shape, seed: u64) {
    let host = Host::new(of, seed);
    let mut card = Card::new(s, &host);
    let want = expected(&host);
    let first = card.results(s);
    let found = outside(&first, &want);
    println!("{of:?}: outside and share of the bound {found:?}");
    assert_eq!(found.map(|f| f.0), [0; 3], "{of:?}: {found:?}");
    let again = runs_again(s, "a boundary", |s| card.run(s).unwrap().unwrap());
    for (t, first) in again.iter().zip(&first) {
        assert_eq!(bits(&s.download(t).unwrap()), bits(first), "{of:?} again");
    }

    probe_boundary_drop_part(true);
    let dropped = card.results(s);
    probe_boundary_drop_part(false);
    let [next, mixed, w] = outside(&dropped, &want);
    assert_eq!(next.0, 0, "{of:?}: the write has no part in it");
    println!("{of:?} without a part: {mixed:?} {w:?}");
    assert!(
        mixed.0 > 0 && w.0 > 0,
        "{of:?} without a part: {mixed:?} {w:?}"
    );

    Session::<T>::probe_hub_misroute(true);
    let astray = card.results(s);
    Session::<T>::probe_hub_misroute(false);
    let [_, mixed, w] = outside(&astray, &want);
    println!("{of:?} astray: {mixed:?} {w:?}");
    assert!(mixed.0 > 0 && w.0 > 0, "{of:?} astray: {mixed:?} {w:?}");
    let back = card.results(s);
    assert_eq!(
        back.map(|t| bits(&t)),
        first.each_ref().map(|t| bits(t)),
        "{of:?} after"
    );
    let other = Card::new(s, &Host::new(of, seed + 100));
    replays(s, &card, &other, &first);
    reads_no_padding(s, &mut card);
}

fn shape([rows, streams, hidden, low]: [usize; 4], format: TileFormat, layout: Layout) -> Shape {
    Shape {
        rows,
        streams,
        hidden,
        low,
        format,
        layout,
    }
}

fn small() -> [Shape; 4] {
    let (bfp8, f32) = (TileFormat::BFP8, TileFormat::FP32);
    [
        shape([3, 4, 256, 64], bfp8, Layout::ByColumn),
        shape([5, 2, 1024, 64], bfp8, Layout::ByColumn),
        shape([16, 3, 128, 32], bfp8, Layout::Interleaved),
        shape([1, 2, 256, 32], f32, Layout::Interleaved),
    ]
}

/// A model's whole shape among them.
#[test]
fn a_boundary_is_its_formula_within_its_bound() {
    let whole = shape([3, 4, 2048, 256], TileFormat::BFP8, Layout::ByColumn);
    tt_tests::backend::with_tiles(46, |s| {
        for (i, of) in small().into_iter().chain([whole]).enumerate() {
            check(s, of, 11 * i as u64 + 3);
        }
    });
}

#[test]
fn what_it_does_not_take_is_said() {
    tt_tests::backend::with_tiles(20, |s| {
        let of = shape([3, 4, 256, 64], TileFormat::BFP8, Layout::ByColumn);
        // More rows than half a tile's, and more parts than there are units.
        for of in [Shape { rows: 17, ..of }, Shape { hidden: 1024, ..of }] {
            let card = Card::new(s, &Host::new(of, 5));
            assert!(card.run(s).unwrap().is_none(), "{of:?}");
        }
        let mut card = Card::new(s, &Host::new(of, 5));
        assert!(card.run(s).unwrap().is_some());
        card.of.streams = 2;
        assert!(matches!(card.run(s), Err(TensorError::Shape(_))));
    });
}

/// A model's layer with `h`'s weights, `inject` held as `inject_as` and the others in BFP8.
fn layer(
    h: &Host,
    d: &burn_tt::TtDevice,
    inject_as: StorageFormat,
) -> HyperConnection<burn_tt::Tt> {
    struct Weights<'a> {
        d: &'a burn_tt::TtDevice,
        /// In the order of the layer's fields, each with how it is held.
        next: std::vec::IntoIter<(Vec<f32>, StorageFormat)>,
    }
    impl ModuleMapper<burn_tt::Tt> for Weights<'_> {
        fn map_float<const D: usize>(
            &mut self,
            param: Param<Tensor<burn_tt::Tt, D>>,
        ) -> Param<Tensor<burn_tt::Tt, D>> {
            let (data, format) = self.next.next().expect("weights for each parameter");
            let t = Tensor::from_data(TensorData::new(data, param.val().shape()), self.d);
            Param::from_tensor(t.with_storage(format))
        }
    }
    let of = h.of;
    // `1 + (scale - 1)` is `scale`: the difference of two values within a factor of two is exact.
    let weight = h.scale.iter().map(|v| v - 1.0).collect();
    let weights = vec![
        (weight, StorageFormat::F32),
        (h.down.clone(), StorageFormat::Bfp8),
        (h.up.clone(), StorageFormat::Bfp8),
        (h.inject.clone(), inject_as),
    ];
    HyperConnection::new(of.streams, of.hidden, of.low, f64::from(EPS), true, d).map(&mut Weights {
        d,
        next: weights.into_iter(),
    })
}

/// How many boundaries the device has been sent as one op.
fn boundaries() -> u64 {
    let sent = burn_tt::server_report();
    let of = sent.iter().filter(|s| s.op == "hyper_boundary");
    of.map(|s| s.jobs).sum()
}

#[test]
fn a_layer_on_tt_is_one_op_eager_and_traced() {
    use burn_tt::{InputPayload, Numerics, Tt};
    use tt_kernels::session::TileChoice;
    let of = shape([3, 4, 256, 64], TileFormat::BFP8, Layout::ByColumn);
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(24)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let host = Host::new(of, 7);
        // The same weights, other inputs.
        let mut other = Host::new(of, 207);
        for (own, from) in [
            (&mut other.scale, &host.scale),
            (&mut other.down, &host.down),
            (&mut other.up, &host.up),
            (&mut other.inject, &host.inject),
        ] {
            own.clone_from(from);
        }
        let inputs = |h: &Host| {
            let widths = [of.streams * of.hidden, of.hidden, of.streams];
            let data = [&h.x, &h.y, &h.w].into_iter().zip(widths);
            data.map(|(v, cols)| {
                let data = TensorData::new(v.clone(), [1, of.rows, cols]);
                Tensor::<Tt, 3>::from_data(data, &d)
            })
            .collect::<Vec<_>>()
        };
        let run = |layer: &HyperConnection<Tt>, t: &[Tensor<Tt, 3>]| {
            let (x, y, w) = (t[0].clone(), t[1].clone(), t[2].clone());
            let (next, mixed, w) = layer.write_and_read(x, y, w);
            [next, mixed, w.expect("weights for the next block")]
        };
        let read = |made: [Tensor<Tt, 3>; 3]| made.map(|t| t.into_data().to_vec::<f32>().unwrap());
        let within = |got: &[Vec<f32>; 3], h: &Host, what: &str| {
            let found = outside(got, &expected(h));
            println!("{what}: {found:?}");
            assert_eq!(found.map(|f| f.0), [0; 3], "{what}: {found:?}");
        };
        let held = layer(&host, &d, StorageFormat::Bfp8);
        let t = inputs(&host);

        let before = boundaries();
        let composed = burn_tt::with_numerics(Numerics::Reference, || read(run(&held, &t)));
        assert_eq!(boundaries(), before, "the reference contract's ops");
        within(&composed, &host, "the reference");

        burn_tt::with_numerics(Numerics::Performance, || {
            let first = run(&held, &t);
            let eager = read(first.clone());
            within(&eager, &host, "eager");

            // On what a boundary left on the card, as a model's next block: one job, no operand copied.
            let [next, mixed, w] = first;
            let before = boundaries();
            let then = read(run(&held, &[next, mixed, w]));
            assert_eq!(boundaries(), before + 1, "one op");
            let mut after = Host::new(of, 7);
            [after.x, after.y, after.w] = eager.clone();
            within(&then, &after, "the next boundary");

            let handle = |t: &Tensor<Tt, 3>| {
                burn_tt::resolve_float_tensor(&t.clone().into_primitive().tensor())
            };
            let handles: Vec<_> = t.iter().map(handle).collect();
            let (trace, captured) =
                burn_tt::TracedInference::capture(&handles.iter().collect::<Vec<_>>(), || {
                    run(&held, &t).iter().map(handle).collect()
                })
                .expect("a trace of it");
            for (got, want) in captured.iter().zip(&eager) {
                assert_eq!(bits(got.as_f32().unwrap()), bits(want), "captured");
            }
            let fed = [&other.x, &other.y, &other.w].map(|v| InputPayload::F32(v.clone()));
            let replayed = trace.run(fed.to_vec()).unwrap();
            let replayed = [0, 1, 2].map(|i: usize| replayed[i].as_f32().unwrap().to_vec());
            within(&replayed, &other, "replayed");

            let before = boundaries();
            let unlike = layer(&host, &d, StorageFormat::F32);
            // New inputs: the replay wrote its own over the captured ones.
            let made = read(run(&unlike, &inputs(&host)));
            within(&made, &host, "weights held unlike");
            assert_eq!(boundaries(), before, "composed in the stream");
        });
    });
}

/// What a boundary costs: a trace of 20 against a trace of one.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter step521_hyper_boundary::a_boundary_s_time"]
fn a_boundary_s_time() {
    use tt_kernels::session::TileChoice;
    use tt_tests::bench::{report, trace_slope_us, Stats};
    tt_tests::backend::with_session(TileChoice::All, |s| {
        for rows in [1, 3, 5] {
            let of = shape([rows, 4, 2048, 256], TileFormat::BFP8, Layout::ByColumn);
            let card = Card::new(s, &Host::new(of, 3));
            let mut time = || {
                trace_slope_us(s, 20, 5, 31, |s| {
                    let made = card.run(s).unwrap().expect("a shape it takes");
                    made.into_iter().for_each(|t| s.free(t).unwrap());
                })
            };
            let us = [time(), time()];
            let key = format!("a boundary of {rows} rows, 4 x 2048 through 256");
            report(&key, "us", "host", Stats::of(us));
        }
    });
}
