//! Attention for a decode step's rows as one op (`Session::attention_rows`, `docs/guide/attention.md`):
//! each key/value head's scores, softmax and `P V` on one unit, the intermediates in
//! L1, where the composition ran ten ops (`Q K^T`, its stacking gather, the scale and mask, the
//! softmax's four, `P`'s gather, `P V` and its stacking gather) with a barrier after each.
//!
//! **Bit for bit the composition** (`burn_tt::set_attention_rows(false)`) on the shapes a decode
//! step attends with: a query row a head read in place from a projection's row (multi-head),
//! grouped query rows folded a key/value head (`[1, kv, groups, d]`), keys and values read in
//! place from a position-major cache, `head_dim` 32, 64 and 128, attended lengths of one to
//! sixteen tiles, and one mask row for every head. The data has full mantissas, signed zeros,
//! subnormals and extremes; the masked positions' keys and values hold NaN and infinities, which
//! the mask takes out of the scores and `P`'s zeros carry into the output as the composition's
//! products do. Every output is compared as bits, NaN payloads included.
//!
//! **The context's row and its packed twin** feed the projection after attention: its product
//! equals the same product of a copy of the row (an element-wise op's twin) bit for bit.
//!
//! **The op is the one that ran:** the report charges each call one job to `attention/rows` and
//! none to the composition's parts, and the other way round with it turned off.
//!
//! **A batch** (`docs/guide/attention.md`): the queries read where RoPE leaves them
//! (sequence `b` on row `b`, not a tile's first) and the context written where the projection
//! reads it (`attention::Placement`), multi-head and grouped, 3 to 34 sequences. Bit for bit the
//! composition, each sequence's context its own alone, and neither side repacked: from a fresh
//! query, one job for attention and one for the projection (the stacked layout took three). A
//! placement's rows land where its items say: two sequences' heads swapped give other rows (the
//! negative control), and overlapping rows are refused.
//!
//! **Negative control:** the composition with the keys' and values' positions permuted (and the
//! mask with them) is the same attention summed in another order; its bits differ, so equal bits
//! here say the order was kept, not only the arithmetic. A reversal is no control: two `K`
//! tiles add commutatively and the lanes' fold is a butterfly, so it gave the same bits.

use burn::tensor::{module::attention, Bool, Tensor, TensorData};
use burn_tensor::ops::AttentionModuleOptions;
use burn_tt::{TileChoice, TtBackend};
use tt_tests::burn_device::{assert_native_model, with_device, Config};

/// Full-mantissa values in about `[-2, 2]`, with a few signed zeros and subnormals, and with
/// `extremes` a few large values: only in the values, since a large query or key makes the
/// softmax one-hot, whose `P` of zeros and ones sums the same in any order.
fn values(seed: u64, n: usize, extremes: bool) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                5 => -0.0,
                11 => 0.0,
                23 => f32::from_bits(0x0000_1234),
                41 if extremes => 37.5,
                67 if extremes => -52.25,
                _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn resident<const D: usize>(
    d: &burn_tt::TtDevice,
    shape: [usize; D],
    data: Vec<f32>,
) -> Tensor<TtBackend, D> {
    let x = Tensor::<TtBackend, D>::from_data(TensorData::new(data, shape), d);
    let _ = (x.clone() * 1.0).sum().into_data();
    x
}

fn bits(t: Tensor<TtBackend, 4>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// One decode step's attention operands, laid out as `Llama`'s are.
struct Case {
    what: String,
    q: Tensor<TtBackend, 4>,
    k: Tensor<TtBackend, 4>,
    v: Tensor<TtBackend, 4>,
    mask: Tensor<TtBackend, 4, Bool>,
}

/// `heads` query heads over `kv` key/value heads of `dim`, attending `len` positions of which
/// the first `pos + 1` are live: `q` is column blocks of one projection row (folded `[1, kv,
/// groups, d]` when grouped), the keys and values column blocks of position-major caches.
#[allow(clippy::too_many_arguments)]
fn case(
    d: &burn_tt::TtDevice,
    heads: usize,
    kv: usize,
    dim: usize,
    len: usize,
    pos: usize,
    seed: u64,
    stacked: bool,
) -> Case {
    let groups = heads / kv;
    let q = if stacked {
        // Each head a row of one stored `[heads, d]` matrix: head `h` at row `h` of its tile.
        resident(d, [1, heads, 1, dim], values(seed, heads * dim, false))
    } else {
        let row = resident(d, [1, 1, heads * dim], values(seed, heads * dim, false));
        row.reshape([1, 1, heads, dim]).swap_dims(1, 2)
    };
    let q = if groups > 1 {
        q.reshape([1, kv, groups, dim])
    } else {
        q
    };
    // The masked positions' keys and values: NaN, infinities and huge values, which only the mask
    // keeps out of the scores.
    let cache = |s: u64, extremes: bool| {
        let mut data = values(s, len * kv * dim, extremes);
        for (i, x) in data.iter_mut().enumerate() {
            if i / (kv * dim) > pos {
                *x = match i % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => 3.0e38,
                };
            }
        }
        resident(d, [1, len, kv * dim], data)
            .reshape([1, len, kv, dim])
            .swap_dims(1, 2)
    };
    let (k, v) = (cache(seed + 1, false), cache(seed + 2, true));
    let later: Vec<bool> = (0..len).map(|p| p > pos).collect();
    let mask = Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(later, [1, 1, 1, len]), d);
    Case {
        what: format!(
            "{heads} heads over {kv}, d {dim}, {len} positions, {} live",
            pos + 1
        ),
        q,
        k,
        v,
        mask,
    }
}

fn options() -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: false,
    }
}

/// The attention's bits and the jobs charged to `attention/rows` and to the composition's parts.
fn run(c: &Case, rows: bool) -> (Vec<u32>, u64, u64) {
    burn_tt::set_attention_rows(rows);
    let call = || {
        attention(
            c.q.clone(),
            c.k.clone(),
            c.v.clone(),
            Some(c.mask.clone()),
            None,
            options(),
        )
    };
    let _ = bits(call());
    let (out, report) = burn_tt::with_report(call);
    burn_tt::set_attention_rows(true);
    assert_native_model(&report);
    let jobs = |p: &str| report.op(p).map_or(0, |s| s.jobs);
    let composed = [
        "attention/qk",
        "attention/scale",
        "attention/softmax",
        "attention/pv",
    ]
    .iter()
    .map(|p| jobs(p))
    .sum();
    (bits(out), jobs("attention/rows"), composed)
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

#[test]
fn attention_rows_are_the_composition_bit_for_bit() {
    with_device(config(), |d| {
        let cases = [
            case(&d, 8, 8, 64, 64, 40, 3, false),
            case(&d, 4, 4, 64, 32, 0, 5, false),
            case(&d, 4, 4, 64, 32, 31, 7, false),
            case(&d, 6, 2, 64, 96, 70, 11, false),
            case(&d, 9, 3, 64, 64, 33, 13, false),
            case(&d, 4, 4, 32, 64, 20, 17, false),
            case(&d, 2, 2, 128, 128, 100, 19, false),
            case(&d, 2, 1, 64, 512, 300, 23, false),
            case(&d, 32, 32, 64, 64, 50, 31, true),
            case(&d, 32, 32, 64, 512, 400, 37, true),
        ];
        for c in &cases {
            let (fused, rows_jobs, composed_jobs) = run(c, true);
            assert_eq!(rows_jobs, 1, "{}: attention as one op", c.what);
            assert_eq!(composed_jobs, 0, "{}: no composed part ran", c.what);
            let (want, rows_off, composed_off) = run(c, false);
            assert_eq!(rows_off, 0, "{}: turned off", c.what);
            assert!(composed_off > 0, "{}: the composition ran", c.what);
            let differing = fused.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing,
                0,
                "{}: {differing} of {} outputs differ from the composition",
                c.what,
                want.len()
            );
            println!("{}: {} outputs equal", c.what, want.len());
            // The context's row and its packed twin, read by the projection after attention: its
            // product equals the same product of a copy (`x * 1`, an element-wise op's twin,
            // `step207`), bit for bit, where the row is long enough to have one.
            let [_, h, _, dim] = c.q.dims();
            if h * dim >= 1024 {
                let ctx = attention(
                    c.q.clone(),
                    c.k.clone(),
                    c.v.clone(),
                    Some(c.mask.clone()),
                    None,
                    options(),
                )
                .swap_dims(1, 2)
                .reshape([1, h * dim]);
                let w = Tensor::<TtBackend, 2>::from_data(
                    TensorData::new(values(41, h * dim * 64, false), [h * dim, 64]),
                    &d,
                );
                let via_twin = ctx.clone().matmul(w.clone());
                let via_copy = (ctx * 1.0).matmul(w);
                let b = |t: Tensor<TtBackend, 2>| -> Vec<u32> {
                    t.into_data()
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                };
                assert_eq!(b(via_twin), b(via_copy), "{}: the context's twin", c.what);
            }
        }
    });
}

/// **A unit's heads in one job** (`attention::items_per_job`, W3): with more heads than units,
/// each kernel runs over every head of its job, each head in its own slots, the mask read once.
/// On one unit (every head in as few jobs as L1 holds) and on three (a ragged deal), multi-head
/// and grouped (four query rows a head, three position tiles a head, a column's `B` stepped an
/// item and the mask's run read again by each), F32 and the batch's NaN-laden masked positions:
/// bit for bit the composition, which reads no slot of another head's. Watched failing (ttsim,
/// 5 sequences of 4 heads on one unit): the maximum's and the sum's `B` held at the job's first
/// head, 1,152 of 1,280 outputs differ; a job's first two heads reading each other's keys, 256.
#[test]
fn a_unit_s_heads_in_one_job_are_each_head_s_own() {
    for tiles in [1usize, 3] {
        let config = Config {
            tiles: Some(TileChoice::Count(tiles)),
            ..Config::default()
        };
        with_device(config, |d| {
            for (batch, shape, seed) in [
                (5, [4, 4, 64, 64, 40], 61),
                (3, [8, 2, 64, 96, 70], 67),
                (2, [2, 2, 128, 128, 100], 71),
            ] {
                let b = batch_data(batch, shape, seed);
                let c = batch_case(&d, &b, 0..batch);
                let (fused, rows_jobs, composed_jobs) = run(&c, true);
                assert_eq!(rows_jobs, 1, "{}: attention as one op", c.what);
                assert_eq!(composed_jobs, 0, "{}: no composed part ran", c.what);
                let (want, _, composed_off) = run(&c, false);
                assert!(composed_off > 0, "{}: the composition ran", c.what);
                let differing = fused.iter().zip(&want).filter(|(a, b)| a != b).count();
                assert_eq!(
                    differing,
                    0,
                    "{} on {tiles} units: {differing} of {} outputs differ from the composition",
                    c.what,
                    want.len()
                );
                println!("{} on {tiles} units: {} outputs equal", c.what, want.len());
            }
        });
    }
}

/// **A unit reads the mask once, in its first job, and its later jobs use that read**
/// (`docs/guide/attention.md`, attention's read rate). With at most three heads a job a
/// unit runs several jobs, of two or three heads (the mask's slot must not move with them), on
/// one and on three units. Each fused call follows a fused call with another mask (more positions
/// masked), so a job that found the previous call's mask in its slot would attend fewer
/// positions: its bits equal the composition's only if every job found this call's mask.
///
/// **Negative control:** the same with every job's mask read dropped (`probe_skip_mask`): the
/// jobs then find the previous call's mask, and the bits differ. So equal bits above say each
/// unit's first job read the mask and its later jobs found it (ttsim: 704 of 1,280 differ on one
/// unit, 1,280 on three). Watched failing with the mask's slot after the keys, where it moves with
/// a job's heads: 1,152 of 1,280 differ on one unit.
#[test]
fn a_unit_s_later_jobs_reuse_its_mask() {
    use tt_kernels::attention::{probe_heads_a_job, probe_skip_mask};
    for tiles in [1usize, 3] {
        let config = Config {
            tiles: Some(TileChoice::Count(tiles)),
            ..Config::default()
        };
        with_device(config, |d| {
            let (batch, seed) = (5, 83);
            let b = batch_data(batch, [4, 4, 64, 64, 40], seed);
            let c = batch_case(&d, &b, 0..batch);
            // The previous call's mask: positions past 9 masked, not past 40.
            let other = batch_data(batch, [4, 4, 64, 64, 9], seed + 10);
            let o = batch_case(&d, &other, 0..batch);
            let (want, _, composed) = run(&c, false);
            assert!(composed > 0, "{}: the composition ran", c.what);
            probe_heads_a_job(3);
            let fused = |skip: bool| {
                let _ = run(&o, true);
                probe_skip_mask(skip);
                let (got, rows_jobs, _) = run(&c, true);
                probe_skip_mask(false);
                assert_eq!(rows_jobs, 1, "{}: attention as one op", c.what);
                got.iter().zip(&want).filter(|(a, b)| a != b).count()
            };
            let differing = fused(false);
            let control = fused(true);
            probe_heads_a_job(0);
            assert_eq!(
                differing,
                0,
                "{} on {tiles} units, three heads a job: {differing} of {} outputs differ from \
                 the composition",
                c.what,
                want.len()
            );
            assert!(
                control > 0,
                "{} on {tiles} units: with no job reading the mask the bits did not change: the \
                 gate cannot see a stale mask",
                c.what
            );
            println!(
                "{} on {tiles} units, three heads a job: {} outputs equal; {control} differ with \
                 the mask unread",
                c.what,
                want.len()
            );
        });
    }
}

#[test]
fn positions_in_another_order_give_other_bits() {
    with_device(config(), |d| {
        let len = 64;
        let c = case(&d, 4, 4, 64, len, len - 1, 29, false);
        let (fused, _, _) = run(&c, true);
        // Position `p` to `(5 p + 3) mod len`: not a reversal, which a two-tile chain's
        // commutative add and the lanes' butterfly fold would sum to the same bits.
        let order: Vec<i64> = (0..len).map(|p| ((5 * p + 3) % len) as i64).collect();
        let order =
            Tensor::<TtBackend, 1, burn::tensor::Int>::from_data(TensorData::new(order, [len]), &d);
        let permuted = Case {
            what: "permuted".into(),
            q: c.q.clone(),
            k: c.k.clone().select(2, order.clone()),
            v: c.v.clone().select(2, order.clone()),
            mask: c.mask.clone().select(3, order),
        };
        let (other, _, _) = run(&permuted, false);
        let differing = fused.iter().zip(&other).filter(|(a, b)| a != b).count();
        println!(
            "permuted positions: {differing} of {} outputs differ",
            other.len()
        );
        assert!(
            differing > 0,
            "the same attention summed in another order gave the same bits: the gate cannot see \
             the order"
        );
    });
}

/// **What a job reaches of L1 is what its op records** (`trace::OpRecord::l1_top`): the job lays its
/// slots from `DATA`'s base (`q`, `K`, the mask, the scores twice, the statistics, `V`, the
/// output), and a busy unit's weight prefetch lands above the highest top the ops before its
/// product recorded (`Session::busy_start`). Watched failing: the top recorded was the job's
/// products' own layouts', far below its `K` and `V` slots, and the 1.7B's step at 512 positions
/// read its next weights over them (`silicon_bench_models::traced_generation`, 256-token prompt).
#[test]
fn a_captured_job_records_the_l1_its_slots_reach() {
    use tt_kernels::attention::Item;
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::session::{Session, TileChoice as Tiles};
    use tt_kernels::tensor::Elem;
    tt_ttsim::fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, Tiles::Count(2), |_, _| {
            Ok(None)
        })
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let (heads, d) = (2usize, 64usize);
        for l in [64usize, 512] {
            let q = s.upload(&values(1, heads * d, false), heads, d).unwrap();
            let k = s
                .upload(&values(2, l * heads * d, false), l, heads * d)
                .unwrap();
            let v = s
                .upload(&values(3, l * heads * d, false), l, heads * d)
                .unwrap();
            let last: Vec<u32> = (0..l).map(|p| u32::from(p + 1 == l)).collect();
            let mask = s.upload_bits(&last, 1, l, Elem::Bool).unwrap();
            let items: Vec<Item> = (0..heads)
                .map(|h| Item::stacked(h, 1, d, [h, 0], [0, h * d], [0, h * d]))
                .collect();
            s.begin_trace().unwrap();
            let out = s
                .attention_rows(
                    &tt_kernels::attention::Rows {
                        of: tt_kernels::attention::Operands {
                            q: &q,
                            k: &k,
                            v: &v,
                            mask: &mask,
                        },
                        items: &items,
                        place: tt_kernels::attention::Placement::stacked(items.len(), 1, d),
                        dims: [1, d, l, d],
                        scale: 0.125,
                        how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                        sinks: None,
                    },
                    tt_tests::harness::BUDGET,
                )
                .unwrap();
            let id = s.end_trace().unwrap();
            let (kt, nt, dvt) = (d / 32, l / 32, d / 32);
            let slots = kt + kt * nt + nt + 2 * nt + 2 + nt * dvt + dvt;
            let reach = tt_isa::l1::DATA.base + slots as u64 * tt_isa::dm::TILE_SLOT;
            let top = s
                .trace_ops(id)
                .unwrap()
                .iter()
                .map(|op| op.l1_top)
                .max()
                .unwrap();
            assert!(
                top >= reach,
                "l {l}: the op recorded L1 to {top:#x}, its slots reach {reach:#x}"
            );
            s.release_trace(id).unwrap();
            for t in [q, k, v, mask, out] {
                s.free(t).unwrap();
            }
        }
    })
    .unwrap();
}

/// A batch's operands as `Llama`'s batched step lays them: `q` the `[batch, heads dim]` rows RoPE
/// leaves (sequence `b` on row `b`), folded `[batch, kv, groups, d]` when grouped, the keys and
/// values each sequence's own position-major block, one mask row for all. From the host data, so
/// a sequence alone can be made from the same values ([`batch_of_one`]).
struct Batch {
    heads: usize,
    kv: usize,
    dim: usize,
    len: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    later: Vec<bool>,
}

fn batch_data(batch: usize, [heads, kv, dim, len, pos]: [usize; 5], seed: u64) -> Batch {
    let cache = |s: u64, extremes: bool| {
        let mut data = values(s, batch * len * kv * dim, extremes);
        for (i, x) in data.iter_mut().enumerate() {
            if (i / (kv * dim)) % len > pos {
                *x = match i % 4 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => 3.0e38,
                };
            }
        }
        data
    };
    Batch {
        heads,
        kv,
        dim,
        len,
        q: values(seed, batch * heads * dim, false),
        k: cache(seed + 1, false),
        v: cache(seed + 2, true),
        later: (0..len).map(|p| p > pos).collect(),
    }
}

/// The sequences `range` of `b` as a case.
fn batch_case(d: &burn_tt::TtDevice, b: &Batch, range: std::ops::Range<usize>) -> Case {
    let (n, groups) = (range.len(), b.heads / b.kv);
    let q_row = b.heads * b.dim;
    let kv_seq = b.len * b.kv * b.dim;
    let q = resident(
        d,
        [n, 1, q_row],
        b.q[range.start * q_row..range.end * q_row].to_vec(),
    )
    .reshape([n, 1, b.heads, b.dim])
    .swap_dims(1, 2);
    let q = if groups > 1 {
        q.reshape([n, b.kv, groups, b.dim])
    } else {
        q
    };
    let cache = |data: &[f32]| {
        resident(
            d,
            [n, b.len, b.kv * b.dim],
            data[range.start * kv_seq..range.end * kv_seq].to_vec(),
        )
        .reshape([n, b.len, b.kv, b.dim])
        .swap_dims(1, 2)
    };
    let mask = Tensor::<TtBackend, 4, Bool>::from_data(
        TensorData::new(b.later.clone(), [1, 1, 1, b.len]),
        d,
    );
    Case {
        what: format!(
            "{} sequences of {} heads over {}, d {}, {} positions",
            n, b.heads, b.kv, b.dim, b.len
        ),
        q,
        k: cache(&b.k),
        v: cache(&b.v),
        mask,
    }
}

/// The context as the projection after attention reads it, `[n, heads d]`.
fn context(c: &Case, heads: usize) -> Tensor<TtBackend, 2> {
    let [n, _, _, dim] = c.q.dims();
    attention(
        c.q.clone(),
        c.k.clone(),
        c.v.clone(),
        Some(c.mask.clone()),
        None,
        options(),
    )
    .reshape([n, heads, 1, dim])
    .swap_dims(1, 2)
    .reshape([n, heads * dim])
}

fn bits2(t: Tensor<TtBackend, 2>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// **A batch's attention reads each sequence's queries where RoPE left them and writes its context
/// where the projection reads it** (`docs/guide/attention.md`): one op, nothing repacked
/// on either side (each sequence's query rows sit on rows that are not a tile's first, which the
/// heads' blocks of a batched product cannot take; and the stacked result was one row of every
/// head of every sequence, which a `[batch, heads d]` context had to repack). Its bits are the
/// composition's, and each sequence's context is that sequence's alone, bit for bit, multi-head
/// and grouped, across a tile row of sequences (34). The projection reads the context as it does a
/// copy of it, bit for bit.
#[test]
fn a_batch_s_queries_and_context_stay_in_their_rows() {
    with_device(config(), |d| {
        for (batch, shape, seed) in [
            (5, [4, 4, 64, 64, 40], 43),
            (3, [6, 2, 64, 96, 70], 47),
            (34, [2, 2, 64, 64, 20], 53),
        ] {
            let b = batch_data(batch, shape, seed);
            let c = batch_case(&d, &b, 0..batch);
            let (fused, rows_jobs, composed_jobs) = run(&c, true);
            assert_eq!(rows_jobs, 1, "{}: attention as one op", c.what);
            assert_eq!(composed_jobs, 0, "{}: no composed part ran", c.what);
            let (want, _, composed_off) = run(&c, false);
            assert!(composed_off > 0, "{}: the composition ran", c.what);
            let differing = fused.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(
                differing, 0,
                "{}: {differing} outputs differ from the composition",
                c.what
            );
            // Each sequence's context is its own, bit for bit, and reaching it moved nothing.
            let ctx = context(&c, b.heads);
            let whole = bits2(ctx.clone());
            let row = b.heads * b.dim;
            for s in 0..batch {
                let alone = bits2(context(&batch_case(&d, &b, s..s + 1), b.heads));
                assert_eq!(
                    whole[s * row..(s + 1) * row],
                    alone[..],
                    "{}: sequence {s}'s context is not its own",
                    c.what
                );
            }
            // From a query no op has read yet (a repack's copy is kept with the tensor it was
            // made from): attention is one job, and the projection of its context one more.
            let w = resident(&d, [row, 64], values(59, row * 64, false));
            let fresh = Case {
                what: c.what.clone(),
                q: batch_case(&d, &b, 0..batch).q,
                k: c.k.clone(),
                v: c.v.clone(),
                mask: c.mask.clone(),
            };
            let (_, report) =
                burn_tt::with_report(|| bits2(context(&fresh, b.heads).matmul(w.clone())));
            let jobs = |p: &str| report.op(p).map_or(0, |s| s.jobs);
            assert_eq!(
                jobs("attention/rows"),
                1,
                "{}: the queries were repacked",
                c.what
            );
            assert_eq!(
                jobs("float_matmul"),
                1,
                "{}: the context was repacked",
                c.what
            );
            // The projection reads the context as it reads a copy of it.
            assert_eq!(
                bits2(ctx.clone().matmul(w.clone())),
                bits2((ctx * 1.0).matmul(w)),
                "{}: the projection of the context",
                c.what
            );
            println!("{}: {} outputs equal, nothing repacked", c.what, want.len());
        }
    });
}

/// **Each head's rows go where its item says, and nowhere else** (`attention::Placement`): a
/// batch placed as RoPE's rows gives each sequence's row of the result its own attention (that
/// sequence alone, stacked, from a query of its own), bit for bit. **Negative control:** the same
/// op with two sequences' first heads' outputs swapped gives rows that differ from their own, so
/// the comparison sees where a head's row lands. Output rows that overlap are refused.
#[test]
fn a_placed_head_s_rows_land_where_its_item_says() {
    use tt_kernels::attention::{Item, Placement};
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::session::{Session, TileChoice as Tiles};
    use tt_kernels::tensor::Elem;
    tt_ttsim::fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, Tiles::Count(4), |_, _| {
            Ok(None)
        })
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let (batch, heads, d, l) = (3usize, 2usize, 64usize, 64usize);
        let qv = values(61, batch * heads * d, false);
        let q = s.upload(&qv, batch, heads * d).unwrap();
        let k = s
            .upload(
                &values(62, batch * l * heads * d, false),
                batch * l,
                heads * d,
            )
            .unwrap();
        let v = s
            .upload(
                &values(63, batch * l * heads * d, true),
                batch * l,
                heads * d,
            )
            .unwrap();
        let later: Vec<u32> = (0..l).map(|p| u32::from(p > 40)).collect();
        let mask = s.upload_bits(&later, 1, l, Elem::Bool).unwrap();
        let dims = [1, d, l, d];
        let op = |s: &mut Session<_>, q: &_, items: &[Item], place: Placement| {
            s.attention_rows(
                &tt_kernels::attention::Rows {
                    of: tt_kernels::attention::Operands {
                        q,
                        k: &k,
                        v: &v,
                        mask: &mask,
                    },
                    items,
                    place,
                    dims,
                    scale: 0.125,
                    how: (SrcRoute::Tf32FromFp32, Fidelity::HiFi4).into(),
                    sinks: None,
                },
                tt_tests::harness::BUDGET,
            )
        };
        let placed: Vec<Item> = (0..batch * heads)
            .map(|i| {
                let (b, h) = (i / heads, i % heads);
                Item {
                    q: [b, h * d],
                    k: [b * l, h * d],
                    v: [b * l, h * d],
                    o: [b, h * d],
                }
            })
            .collect();
        let place = Placement {
            q_step: [1, 0],
            o_step: [1, 0],
            out: [batch, heads * d],
        };
        let out = tt_tests::kept::runs_again(&mut s, "attention over rows", |s| {
            op(s, &q, &placed, place).unwrap()
        });
        let got: Vec<u32> = s
            .download(&out)
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        s.free(out).unwrap();
        // Each sequence alone: its own query row, stacked.
        let row = heads * d;
        let mut own = Vec::new();
        for b in 0..batch {
            let qb = s.upload(&qv[b * row..(b + 1) * row], 1, row).unwrap();
            let items: Vec<Item> = (0..heads)
                .map(|h| Item::stacked(h, 1, d, [0, h * d], [b * l, h * d], [b * l, h * d]))
                .collect();
            let out = op(&mut s, &qb, &items, Placement::stacked(heads, 1, d)).unwrap();
            own.extend(s.download(&out).unwrap().iter().map(|x| x.to_bits()));
            s.free(out).unwrap();
            s.free(qb).unwrap();
        }
        assert_eq!(
            got, own,
            "a placed batch's rows are not each sequence's own"
        );
        // Negative control: sequences 0 and 1 swap their first heads' outputs.
        let mut swapped = placed.clone();
        swapped[0].o = [1, 0];
        swapped[heads].o = [0, 0];
        let out = op(&mut s, &q, &swapped, place).unwrap();
        let wrong: Vec<u32> = s
            .download(&out)
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        s.free(out).unwrap();
        let differing = wrong.iter().zip(&own).filter(|(a, b)| a != b).count();
        println!("swapped heads: {differing} of {} outputs differ", own.len());
        assert!(differing > 0, "a misplaced head's rows went unseen");
        // Two heads' output rows on one place are refused.
        let mut overlapping = placed.clone();
        overlapping[1].o = [0, 32];
        assert!(
            op(&mut s, &q, &overlapping, place).is_err(),
            "overlapping rows taken"
        );
        for t in [q, k, v, mask] {
            s.free(t).unwrap();
        }
    })
    .unwrap();
}
