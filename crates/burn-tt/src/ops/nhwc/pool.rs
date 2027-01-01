//! Pooling over NHWC tables, without staging 32 windows at a time.
//!
//! A window is the input places its taps read along the height times those along the width, padding left out
//! ([`Axis`]), for regular and adaptive pooling alike. Tap `t` of every window is one select of the input table's rows
//! (`[positions, c]`, any `c`), and a pool folds the taps in the window's order, element-wise on whole tables. A gradient
//! goes the other way: for each input cell the windows that hold it, in order, each one select of the output
//! gradient's table. The folds add and compare in the order of the staged path (`ops/pool.rs`), so both give the same
//! bits. F32 only.

use super::*;

/// The input places that each output place's window reads along one axis, in order, padding left out.
pub(in crate::ops) struct Axis {
    places: Vec<Vec<usize>>,
    len: usize,
}

/// A regular window along one axis: `taps` taps `dilation` apart, moved by `stride` over the padded input.
#[derive(Copy, Clone)]
pub(in crate::ops) struct Window {
    pub taps: usize,
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
}

impl Axis {
    /// `out` windows over `len` places.
    pub(in crate::ops) fn regular(len: usize, out: usize, w: Window) -> Self {
        let places = |y: usize| {
            let at = |t| tap_at(y, t, w.stride, w.dilation, w.padding, len);
            (0..w.taps).filter_map(at).collect()
        };
        Self {
            places: (0..out).map(places).collect(),
            len,
        }
    }

    /// The `out` near-equal ranges of `len` places.
    pub(in crate::ops) fn adaptive(len: usize, out: usize) -> Self {
        let range = |y: usize| y * len / out..((y + 1) * len).div_ceil(out);
        Self {
            places: (0..out).map(|y| range(y).collect()).collect(),
            len,
        }
    }

    /// For each input place the output places whose windows read it, in order.
    fn readers(&self) -> Self {
        let mut places = vec![Vec::new(); self.len];
        for (y, window) in self.places.iter().enumerate() {
            for &i in window {
                places[i].push(y);
            }
        }
        Self {
            len: self.places.len(),
            places,
        }
    }

    /// How many places each window reads.
    pub(in crate::ops) fn lens(&self) -> Vec<usize> {
        self.places.iter().map(Vec::len).collect()
    }

    /// The most places a window reads.
    fn widest(&self) -> usize {
        self.places.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// The places as a key to what is made of them.
    fn key(&self) -> impl Iterator<Item = usize> + '_ {
        let windows = self.places.iter();
        let windows = windows.flat_map(|w| std::iter::once(w.len()).chain(w.iter().copied()));
        [self.len, self.places.len()].into_iter().chain(windows)
    }
}

/// A pool's windows over `[n, c, h, w]`.
pub(in crate::ops) struct Pool {
    x: [usize; 4],
    axes: [Axis; 2],
}

/// What a tap that a window does not have reads.
#[derive(Copy, Clone, PartialEq)]
enum Missing {
    /// The select's zero row.
    Zero,
    /// The window's first tap again, which neither a maximum nor its place notices.
    First,
}

impl Pool {
    /// `None` where tables do not serve: a window of padding alone, a tensor that is not F32 on a device that keeps
    /// it, or a table too long for I32 indices.
    pub(in crate::ops) fn new(x: &TtTensor, axes: [Axis; 2]) -> Option<Self> {
        let pool = Self {
            x: shape4(x)?,
            axes,
        };
        let whole = (pool.axes.iter()).all(|a| a.places.iter().all(|w| !w.is_empty()));
        let [n, _, h, w] = pool.x;
        let [_, _, oh, ow] = pool.y();
        let short = (n * h * w).max(n * oh * ow) < i32::MAX as usize;
        (whole && short && is_f32_table(x)).then_some(pool)
    }

    /// The output's shape.
    fn y(&self) -> [usize; 4] {
        let [n, c, ..] = self.x;
        let [oh, ow] = [0, 1].map(|a| self.axes[a].places.len());
        [n, c, oh, ow]
    }

    /// The most taps a window has.
    pub(in crate::ops) fn taps(&self) -> usize {
        self.axes[0].widest() * self.axes[1].widest()
    }

    /// Tap `tap` of every window of `axes`, over the batch: the rows of `table` it reads, as a table of its own.
    /// `table` has the `n` images of the axes' inputs.
    fn tap(&self, table: &TtTensor, axes: &[Axis; 2], tap: usize, missing: Missing) -> TtTensor {
        let n = self.x[0];
        let [h, w] = [0, 1].map(|a| axes[a].len);
        let [oh, ow] = [0, 1].map(|a| axes[a].places.len());
        let wide = axes[1].widest().max(1);
        let (ty, tx) = (tap / wide, tap % wide);
        let place = |y: usize, x: usize| -> Option<usize> {
            let (rows, cols) = (&axes[0].places[y], &axes[1].places[x]);
            let first = || Some(rows.first()? * w + cols.first()?);
            let at = || Some(rows.get(ty)? * w + cols.get(tx)?);
            at().or_else(|| (missing == Missing::First).then(first)?)
        };
        let ragged = (0..oh * ow).any(|q| place(q / ow, q % ow).is_none());
        let what = match missing {
            Missing::Zero => "pool tap, else zeros",
            Missing::First => "pool tap, else the first",
        };
        let key = [n, tap].into_iter().chain(axes[0].key());
        let indices = geometry(
            table.device,
            what,
            key.chain(axes[1].key()).collect(),
            [1, n * oh * ow],
            || {
                let row = |q: usize| {
                    let (b, q) = (q / (oh * ow), q % (oh * ow));
                    place(q / ow, q % ow).map_or(n * h * w, |at| b * h * w + at) as u32
                };
                (0..n * oh * ow).map(row).collect()
            },
        );
        select_taps(table, &indices, ragged)
    }

    /// A `[positions, 1]` column with `of(y, x)` in each window's row.
    fn column(
        &self,
        x: &TtTensor,
        what: &'static str,
        dtype: DType,
        key: Vec<usize>,
        of: impl Fn(usize, usize) -> u32,
    ) -> TtTensor {
        let [n, _, oh, ow] = self.y();
        let dims = [n * oh * ow, 1];
        let keys = [n].into_iter().chain(self.axes.iter().flat_map(Axis::key));
        cached_metadata(
            x.device,
            what,
            keys.chain(key).collect(),
            dims,
            burn_backend::Shape::new(dims),
            dtype,
            || {
                let windows = (0..dims[0]).map(|q| q % (oh * ow));
                windows.map(|q| of(q / ow, q % ow)).collect()
            },
        )
    }

    /// Each window's divisor, `divisors` a window of one image.
    fn divisors(&self, x: &TtTensor, divisors: &[usize]) -> TtTensor {
        let ow = self.axes[1].places.len();
        let of = |y: usize, x: usize| (divisors[y * ow + x] as f32).to_bits();
        self.column(x, "pool divisors", DType::F32, divisors.to_vec(), of)
    }

    /// The mean of each window: its sum in order, over its divisor (`divisors`: one image's windows).
    pub(in crate::ops) fn mean(&self, x: &TtTensor, divisors: &[usize]) -> TtTensor {
        let input = table(x, self.x);
        let tap = |t| self.tap(&input, &self.axes, t, Missing::Zero);
        // From `+0`, as a reduction begins.
        let first = float::float_add_scalar(tap(0), 0.0.into());
        let sum = (1..self.taps()).fold(first, |sum, t| float::float_add(sum, tap(t)));
        nhwc_view(&float::float_div(sum, self.divisors(x, divisors)), self.y())
    }

    /// The maximum of each window and its place in the image, row-major: the first NaN, else the first maximum.
    pub(in crate::ops) fn max_with_indices(&self, x: &TtTensor) -> (TtTensor, TtTensor) {
        let input = table(x, self.x);
        let w = self.x[3];
        let wide = self.axes[1].widest();
        // How far a tap is from its window's first, which is the same in every window that has it.
        let step = |a: usize, t: usize| {
            let mut has = self.axes[a]
                .places
                .iter()
                .filter_map(|p| Some(p.get(t)? - p[0]));
            has.next().unwrap_or(0)
        };
        let from_first = |t: usize| step(0, t / wide) * w + step(1, t % wide);
        let bools = burn_backend::BoolDType::Native;
        let mut best = self.tap(&input, &self.axes, 0, Missing::First);
        let mut nan = float::float_is_nan(best.clone(), bools);
        let mut place = native_zeros(best.shape(), &x.device, DType::I32)
            .unwrap_or_else(|| fail("pooling", "no zeros for the places"));
        for t in 1..self.taps() {
            let next = self.tap(&input, &self.axes, t, Missing::First);
            let take;
            (best, nan, take) = first_greatest(best, nan, next);
            place = super::super::int::int_mask_fill(place, take, (from_first(t) as i64).into());
        }
        let first =
            |y: usize, x: usize| (self.axes[0].places[y][0] * w + self.axes[1].places[x][0]) as u32;
        let first = self.column(x, "pool firsts", DType::I32, vec![w], first);
        let place = super::super::int::int_add(place, first);
        (nhwc_view(&best, self.y()), nhwc_view(&place, self.y()))
    }

    /// Each input cell's sum, in the windows' order, of what `of(reader)` gives of the windows that hold it: the
    /// `reader`th of each, zeros where a cell has fewer.
    fn spread(&self, of: impl Fn(&[Axis; 2], usize) -> TtTensor) -> TtTensor {
        let readers = [0, 1].map(|a| self.axes[a].readers());
        let count = readers[0].widest() * readers[1].widest();
        let first = float::float_add_scalar(of(&readers, 0), 0.0.into());
        let sum = (1..count).fold(first, |sum, k| float::float_add(sum, of(&readers, k)));
        nhwc_view(&sum, self.x)
    }

    /// The gradient of [`Pool::mean`]'s input.
    pub(in crate::ops) fn mean_backward(&self, grad: &TtTensor, divisors: &[usize]) -> TtTensor {
        let grads = table(grad, self.y());
        let each = float::float_div(grads, self.divisors(grad, divisors));
        self.spread(|readers, k| self.tap(&each, readers, k, Missing::Zero))
    }

    /// The gradient of a maximum's input: a window's goes to the cell that `indices` names.
    pub(in crate::ops) fn max_backward(&self, grad: &TtTensor, indices: &TtTensor) -> TtTensor {
        let (grads, chosen) = (table(grad, self.y()), table(indices, self.y()));
        let [n, _, h, w] = self.x;
        let dims = [n * h * w, 1];
        let cells = geometry(grad.device, "pool cells", vec![n, h, w], dims, || {
            (0..dims[0]).map(|i| (i % (h * w)) as u32).collect()
        });
        self.spread(|readers, k| {
            // A cell that has no such reader takes a zero, wherever the zero beside it points.
            let [grads, chosen] = [&grads, &chosen].map(|t| self.tap(t, readers, k, Missing::Zero));
            let bools = burn_backend::BoolDType::Native;
            let here = super::super::int::int_equal(chosen, cells.clone(), bools);
            float::float_mask_fill(grads, super::super::bool::bool_not(here), 0.0.into())
        })
    }
}

/// Whether `x` is an F32 tensor of a device that keeps tensors.
fn is_f32_table(x: &TtTensor) -> bool {
    x.dtype() == DType::F32 && x.is_storable() && crate::server::supports_dram(x.device)
}

/// A step of a maximum's fold: of `best` so far (`nan`: where it is one) and `next`, the first NaN, else the first
/// maximum; where the result is a NaN; and where it is `next`'s.
pub(super) fn first_greatest(
    best: TtTensor,
    nan: TtTensor,
    next: TtTensor,
) -> (TtTensor, TtTensor, TtTensor) {
    use super::super::bool::{bool_and, bool_not, bool_or};
    let bools = burn_backend::BoolDType::Native;
    let is_nan = float::float_is_nan(next.clone(), bools);
    let greater = float::float_greater(next.clone(), best.clone(), bools);
    let take = bool_and(bool_not(nan.clone()), bool_or(greater, is_nan.clone()));
    let best = float::float_mask_where(best, take.clone(), next);
    (best, bool_or(nan, is_nan), take)
}
