//! The KV write as one op (`docs/plans/inkling-loop.md` C6): a decode step's keys or values that
//! lie a head a row (`[1, kv_heads, 1, head_dim]` stored as `[kv_heads, head_dim]`, as a per-head
//! norm or RoPE leaves them) are written into a position-major cache's row by one segment scatter
//! (`Session::scatter_row_segments_into`), with no repack of them into the row first.
//!
//! The claims, through `FixedWrite::write` in a traced step whose state is the cache (written in
//! place, `step199`), BF16 and F32, on a cache's shapes (Inkling's 8 heads of 128, 4 of 64, 3 of
//! 32 -- an odd head count -- over 64 and 40 positions, the last tile row ragged), at positions of
//! both face-row parities and both face rows, the ragged tile row's among them:
//! - **Bit for bit the host's write:** after the capture and every replay, each cache holds every
//!   written row as the step's heads side by side and every other row as it was, the state carried
//!   from replay to replay. The new rows are picked on the card from a table by the position, so
//!   every replay writes other bits.
//! - **Bit for bit the path it replaces:** the same steps with `burn_tt::set_kv_write_fused(false)`
//!   (`TT_KV_WRITE_FUSED=0`: the repack and row scatter) leave the same caches.
//! - **One op a write, no repack:** the trace's writes are segment scatters, one a cache, and no op
//!   of it repacks; the replaced path's trace repacks before each of its row scatters.
//! - **Values that lie as one row** (a projection's, heads as its column blocks) take the row
//!   scatter as before, with no repack and no segment scatter; an eager write (a copy) takes the
//!   repack and row scatter, and writes the same row.
//!
//! **Negative controls:** the caches differ from the host's write at the next position and from it
//! with the heads in reverse order, so equal bits above say each head landed in its own columns of
//! the row the card's index names. The mechanism's own controls (the records' counts and B's index
//! copies, each needed) are host-only: `tt_kernels::index::tests`.

use burn::tensor::{DType, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, SharedStateTraces, TileChoice, TtBackend, TtDevice, TtTensor};
use tt_models::kv_cache::{CacheLayout, FixedCache};
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

/// One cache's shapes.
#[derive(Clone, Copy, Debug)]
struct Shape {
    kv: usize,
    d: usize,
    max_len: usize,
    dtype: DType,
}

impl Shape {
    fn width(self) -> usize {
        self.kv * self.d
    }
}

/// `n` datums' bits of `dtype`: normal finite values of both signs and signed zeros, which a
/// widening (BF16 to F32 through `Src`) keeps bit for bit.
fn datums(seed: u64, n: usize, dtype: DType) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let sign = ((x >> 63) as u32) << 31;
            let exponent = (100 + (x >> 20) % 50) as u32;
            let f = match i % 53 {
                7 => sign,
                _ => sign | exponent << 23 | (x as u32 & 0x7f_ffff),
            };
            match dtype {
                DType::BF16 => f >> 16,
                _ => f,
            }
        })
        .collect()
}

fn upload(bits: &[u32], shape: [usize; 2], dtype: DType, d: &TtDevice) -> Tensor<TtBackend, 2> {
    let data = match dtype {
        DType::BF16 => {
            let mut t = TensorData::new(bits.iter().map(|&b| b as u16).collect(), shape);
            t.dtype = DType::BF16;
            t
        }
        _ => TensorData::new(
            bits.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(),
            shape,
        ),
    };
    Tensor::<TtBackend, 2>::from_data(data, (d, dtype)).to_device(d)
}

/// A tensor's bits as the card holds them (read from its buffer, not any host copy).
fn device_bits(t: &TtTensor) -> Vec<u32> {
    let mut data = t.download_device();
    match data.dtype {
        DType::BF16 => {
            data.dtype = DType::U16;
            data.to_vec::<u16>()
                .unwrap()
                .into_iter()
                .map(u32::from)
                .collect()
        }
        _ => data
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect(),
    }
}

fn primitive<const D: usize>(t: Tensor<TtBackend, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        _ => unreachable!(),
    }
}

fn int_primitive<const D: usize>(t: Tensor<TtBackend, D, Int>) -> TtTensor {
    t.into_primitive()
}

fn position(p: i32, d: &TtDevice) -> TtTensor {
    let t = Tensor::<TtBackend, 1, Int>::from_data([p], d).add_scalar(0);
    let t = int_primitive(t);
    t.ensure_resident();
    t
}

/// How the step's new keys or values lie.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lie {
    /// A head a row: `[kv, d]` rows picked from a table by the position.
    HeadRows,
    /// One row, the heads its column blocks: a `[1, w]` row picked from a table, viewed as heads.
    OneRow,
}

/// The step's new keys or values (`[1, kv, 1, d]`) at `at`, from `table` (`[max_len kv, d]` for
/// [`Lie::HeadRows`], `[max_len, w]` for [`Lie::OneRow`]), and the host's: row `p`'s.
fn new_heads(
    table: &Tensor<TtBackend, 2>,
    at: Tensor<TtBackend, 1, Int>,
    s: Shape,
    lie: Lie,
) -> Tensor<TtBackend, 4> {
    let dev = table.device();
    match lie {
        Lie::HeadRows => {
            let idx = Tensor::<TtBackend, 1, Int>::arange(0..s.kv as i64, &dev)
                + at.mul_scalar(s.kv as i64).expand([s.kv]);
            table.clone().select(0, idx).reshape([1, s.kv, 1, s.d])
        }
        Lie::OneRow => table
            .clone()
            .select(0, at)
            .reshape([1, 1, s.kv, s.d])
            .swap_dims(1, 2),
    }
}

/// The host's new row at `p` from `table`'s bits: every head's datums side by side.
fn host_row(table: &[u32], p: usize, s: Shape) -> Vec<u32> {
    table[p * s.width()..(p + 1) * s.width()].to_vec()
}

/// The host's write of `row` at `p` into a cache's bits.
fn host_write(cache: &mut [u32], p: usize, row: &[u32]) {
    cache[p * row.len()..(p + 1) * row.len()].copy_from_slice(row);
}

/// The traced step over a fresh cache of `s` (one layer), captured at `positions[0]` and replayed
/// at the rest: each cache's bits after each run, and the trace's ops.
fn traced(
    d: &TtDevice,
    s: Shape,
    lie: Lie,
    positions: &[i32],
    tables: &[Vec<u32>; 2],
) -> (Vec<[Vec<u32>; 2]>, Vec<&'static str>) {
    let layout = CacheLayout::for_heads(s.kv, s.d);
    assert!(matches!(layout, CacheLayout::PositionMajor { .. }));
    let cache = FixedCache::<TtBackend>::zeros_in(1, layout, s.max_len, s.dtype, d);
    // A known cache to write over: its datums, uploaded in place of the zeros.
    let state: Vec<TtTensor> = (0..2)
        .map(|i| {
            let bits = datums(50 + i as u64, s.max_len * s.width(), s.dtype);
            let t = primitive(upload(&bits, [s.max_len, s.width()], s.dtype, d).reshape([
                1,
                1,
                s.max_len,
                s.width(),
            ]));
            t.ensure_resident();
            t
        })
        .collect();
    let table_shape = match lie {
        Lie::HeadRows => [s.max_len * s.kv, s.d],
        Lie::OneRow => [s.max_len, s.width()],
    };
    let tables: Vec<Tensor<TtBackend, 2>> = tables
        .iter()
        .map(|bits| {
            let t = upload(bits, table_shape, s.dtype, d);
            primitive(t.clone()).ensure_resident();
            t
        })
        .collect();
    // What the step reads besides its state on the card before the capture (the cache's
    // positions, the heads' rows), so the planned capture's graph is its plan pass's.
    let warm = Tensor::<TtBackend, 1, Int>::from_primitive(position(positions[0], d));
    let _ = cache.step_write(warm.clone()).later().into_data();
    let _ = new_heads(&tables[0], warm, s, lie).into_data();
    let mut set = SharedStateTraces::<usize>::new(state.clone()).unwrap();
    // Each path's plan its own: one cached under the other's graph would be refused, then made.
    set.set_plan_scope(309 << 8 | u64::from(burn_tt::kv_write_fused()) << 4 | lie as u64);
    let pp = position(positions[0], d);
    let p = pp.clone();
    let st = state.clone();
    let (cache_ref, tables_ref) = (&cache, &tables);
    let captures = burn_tt::probe_captures(*d).unwrap();
    set.capture(0, &[&pp], || {
        let at = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
        let write = cache_ref.step_write(at.clone());
        let new: Vec<TtTensor> = (0..2)
            .map(|i| {
                let old =
                    Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(st[i].clone()));
                let heads = new_heads(&tables_ref[i], at.clone(), s, lie);
                primitive(write.write(old, heads))
            })
            .collect();
        (vec![int_primitive(at.add_scalar(0))], new)
    })
    .unwrap();
    // Planned for L1 residency, and the planned capture taken: its plan pass and itself, no
    // third (plain) capture after a refusal.
    assert_eq!(
        burn_tt::probe_captures(*d).unwrap() - captures,
        2,
        "{s:?} {lie:?}: the residency-planned capture was refused"
    );
    let read = |set: &SharedStateTraces<usize>| -> [Vec<u32>; 2] {
        [device_bits(&set.state()[0]), device_bits(&set.state()[1])]
    };
    let mut caches = vec![read(&set)];
    for &p in &positions[1..] {
        set.get(0)
            .unwrap()
            .run(vec![InputPayload::Bits(vec![p as u32])])
            .unwrap();
        caches.push(read(&set));
    }
    let ops = set
        .get(0)
        .unwrap()
        .ops()
        .unwrap()
        .into_iter()
        .map(|op| op.what)
        .collect();
    (caches, ops)
}

/// The host's caches after each of `positions`' writes, carried.
fn host_caches(s: Shape, positions: &[i32], tables: &[Vec<u32>; 2]) -> Vec<[Vec<u32>; 2]> {
    let mut caches: [Vec<u32>; 2] =
        std::array::from_fn(|i| datums(50 + i as u64, s.max_len * s.width(), s.dtype));
    positions
        .iter()
        .map(|&p| {
            for i in 0..2 {
                let row = host_row(&tables[i], p as usize, s);
                host_write(&mut caches[i], p as usize, &row);
            }
            caches.clone()
        })
        .collect()
}

/// The trace's lists `f` picks: each op's name is its lists' (`a + b` for an op of two).
fn count(ops: &[&str], f: impl Fn(&str) -> bool) -> usize {
    ops.iter()
        .flat_map(|w| w.split(" + "))
        .filter(|w| f(w))
        .count()
}

const SHAPES: [Shape; 4] = [
    Shape {
        kv: 8,
        d: 128,
        max_len: 64,
        dtype: DType::BF16,
    },
    Shape {
        kv: 4,
        d: 64,
        max_len: 40,
        dtype: DType::BF16,
    },
    Shape {
        kv: 3,
        d: 32,
        max_len: 40,
        dtype: DType::BF16,
    },
    Shape {
        kv: 4,
        d: 64,
        max_len: 64,
        dtype: DType::F32,
    },
];

#[test]
fn a_decode_step_writes_its_heads_into_the_cache_row_by_one_op() {
    with_device(config(), |d| {
        for s in SHAPES {
            let positions: Vec<i32> = [17, 36, 5, s.max_len as i32 - 1, 16]
                .into_iter()
                .filter(|&p| p < s.max_len as i32)
                .collect();
            let tables = [
                datums(7, s.max_len * s.width(), s.dtype),
                datums(8, s.max_len * s.width(), s.dtype),
            ];
            let want = host_caches(s, &positions, &tables);

            burn_tt::set_kv_write_fused(true);
            let (fused, fused_ops) = traced(&d, s, Lie::HeadRows, &positions, &tables);
            burn_tt::set_kv_write_fused(false);
            let (replaced, replaced_ops) = traced(&d, s, Lie::HeadRows, &positions, &tables);
            burn_tt::set_kv_write_fused(true);

            for (k, &p) in positions.iter().enumerate() {
                for i in 0..2 {
                    let what = format!("{s:?}, cache {i} after position {p}");
                    let differing = fused[k][i]
                        .iter()
                        .zip(&want[k][i])
                        .filter(|(a, b)| a != b)
                        .count();
                    assert_eq!(differing, 0, "{what}: against the host's write");
                    assert_eq!(fused[k][i], replaced[k][i], "{what}: against the repack");
                }
            }
            let segments = |w: &str| w == "resident row scatter (segments)";
            let repacks = |w: &str| w.contains("repack");
            let rows = |w: &str| w == "resident row scatter";
            assert_eq!(count(&fused_ops, segments), 2, "{s:?}: {fused_ops:?}");
            assert_eq!(count(&fused_ops, repacks), 0, "{s:?}: {fused_ops:?}");
            assert_eq!(count(&fused_ops, rows), 0, "{s:?}: {fused_ops:?}");
            assert_eq!(count(&replaced_ops, segments), 0, "{s:?}: {replaced_ops:?}");
            assert!(
                count(&replaced_ops, repacks) >= 2,
                "{s:?}: {replaced_ops:?}"
            );
            assert_eq!(count(&replaced_ops, rows), 2, "{s:?}: {replaced_ops:?}");
            println!(
                "{s:?}: {} positions bit for bit; ops {fused_ops:?} against {replaced_ops:?}",
                positions.len()
            );

            // The negative controls: the next position's write, and the heads reversed.
            let last = positions.len() - 1;
            let p = positions[last] as usize;
            let mut moved = want[last].clone();
            let mut reversed = want[last].clone();
            for i in 0..2 {
                let row = host_row(&tables[i], p, s);
                let next = (p + 1) % s.max_len;
                moved[i] = want[last.saturating_sub(1)][i].clone();
                host_write(&mut moved[i], next, &row);
                let flipped: Vec<u32> = row
                    .chunks(s.d)
                    .rev()
                    .flat_map(|h| h.iter().copied())
                    .collect();
                host_write(&mut reversed[i], p, &flipped);
                assert_ne!(fused[last][i], moved[i], "{s:?}: the next position's write");
                assert_ne!(fused[last][i], reversed[i], "{s:?}: the heads reversed");
            }
        }
    });
}

/// Values that already lie as one row take the row scatter, which reads them where they lie: no
/// segment scatter and no repack. An eager write (a copy of the cache) takes the repack and row
/// scatter as before, and writes the same row.
#[test]
fn one_row_takes_the_row_scatter_and_an_eager_write_is_unchanged() {
    with_device(config(), |d| {
        let s = SHAPES[0];
        let positions = [33, 2];
        let tables = [
            datums(9, s.max_len * s.width(), s.dtype),
            datums(10, s.max_len * s.width(), s.dtype),
        ];
        let want = host_caches(s, &positions, &tables);
        let (got, ops) = traced(&d, s, Lie::OneRow, &positions, &tables);
        assert_eq!(got, want, "one row's writes");
        assert_eq!(
            count(&ops, |w| w == "resident row scatter (segments)"),
            0,
            "{ops:?}"
        );
        assert_eq!(count(&ops, |w| w.contains("repack")), 0, "{ops:?}");
        assert_eq!(count(&ops, |w| w == "resident row scatter"), 2, "{ops:?}");

        // Eager: a copy of the cache with the row written; the cache itself as it was.
        let layout = CacheLayout::for_heads(s.kv, s.d);
        let cache = FixedCache::<TtBackend>::zeros_in(1, layout, s.max_len, s.dtype, &d);
        let bits = datums(50, s.max_len * s.width(), s.dtype);
        let old = upload(&bits, [s.max_len, s.width()], s.dtype, &d).reshape([
            1,
            1,
            s.max_len,
            s.width(),
        ]);
        let table = upload(&tables[0], [s.max_len * s.kv, s.d], s.dtype, &d);
        let at = Tensor::<TtBackend, 1, Int>::from_primitive(position(21, &d));
        let heads = new_heads(&table, at.clone(), s, Lie::HeadRows);
        let _ = device_bits(&primitive(heads.clone()));
        let (written, report) =
            burn_tt::with_report(|| cache.step_write(at).write(old.clone(), heads));
        assert_native_model(&report);
        let mut want = bits.clone();
        host_write(&mut want, 21, &host_row(&tables[0], 21, s));
        assert_eq!(device_bits(&primitive(written)), want, "the eager write");
        assert_eq!(device_bits(&primitive(old)), bits, "the cache itself");
    });
}
