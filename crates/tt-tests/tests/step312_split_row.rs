//! E3a of `docs/plans/inkling-loop.md`: attention's head split of a one-row projection
//! (`[1, h hd]` as `[h, hd]`, q, k and v before their norms and clips) as a **spread row move**
//! (`tt_kernels::tensor::split_row`, `Session::split_row`), and a padded vocabulary's logits
//! narrowed to the real one (`[1, 201024]` to `[1, 200058]`) as a **read view** of the same slots
//! (`DramTensor::read_view`), both taken where `burn_tt` materialises a view (`TtTensor::to_dram`),
//! not in `float_reshape` or a fuser: the ops the fusers see do not change. On by default (kept
//! 2026-12-11, `docs/plans/inkling-codesign-loop.md` card B2); `burn_tt::set_split_row(false)`
//! restores the per-element repack (and the prefix's copy) for this gate's comparison.
//!
//! The claims, on ttsim:
//! - **The move.** `Session::split_row` of row `r`'s `k` values from column `c0` into rows of `w`
//!   is today's per-element repack of the same mapping (`Session::repack`, `repack_bf16`) and the
//!   host's layout, bit for bit on raw patterns (signed zeros, infinities, NaN payloads,
//!   subnormals): F32 and BF16, `w` 16, 32, 48 and 128, one row and a later row of a taller source
//!   (the second face pair), from a later tile, a `k` ending half way through a tile, and output
//!   past one tile row. `w = 32` of a whole row is `Session::pack_row`'s layout. Refused, as
//!   errors: `w` not a multiple of 16, a start inside a tile, `k` not rows of `w`, past the
//!   source, a BFP source.
//! - **Negative controls.** A destination row off by one head and the face halves swapped
//!   (`tensor::probe_split_row`) are caught: their bits differ from the repack's.
//! - **The view.** A prefix narrow then a chain (a softcap) is the copied result bit for bit,
//!   eagerly on `TtBackend` and traced on `Tt`, and costs no entry. A product reading the view as
//!   `A` (its `K` padding needed zero) repairs a copy: the parent's columns past the view are
//!   intact. With copy on repair disabled (`session::probe_repair_views_in_place`) the parent's
//!   tail is seen zeroed: the control the copy guards.
//! - **The block.** A toy Inkling attention block (q, k and the position state split and
//!   L2-clipped, v split and normed) with the lm head's narrow and softcap, traced on
//!   `burn_tt::Tt` at Inkling's head shapes and the toy's: the same bits with the knob on and off,
//!   the same entries (each op's label and lists) apart from each repack entry becoming a split
//!   row entry and the narrow's copy gone. The entry counts are printed (MEASURE).

#![cfg(not(feature = "silicon"))]

use burn::tensor::{Tensor, TensorData};
use tt_device::Device;
use tt_kernels::session::PACKED_A_K_TILES;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{
    probe_split_row, probe_twin_row_shift, DramTensor, Elem, Pad, RowSplit, SplitRowProbe,
};
use tt_tests::tp::fractions;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// Raw F32 patterns: specials every few datums, the rest varied.
fn words(seed: u64, n: usize) -> Vec<u32> {
    const SPECIAL: [u32; 9] = [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_1234, // a quiet NaN's payload
        0x7f80_0001, // a signalling NaN
        0x0000_0001, // the smallest subnormal
        0x807f_ffff, // the largest negative subnormal
        0x7f7f_ffff, // f32::MAX
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 5 {
                2 => SPECIAL[(s >> 59) as usize % SPECIAL.len()],
                _ => (s >> 32) as u32,
            }
        })
        .collect()
}

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(12),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// `(source rows, source cols, row, first column, output rows, w, stride)`.
const CASES: [(usize, usize, usize, usize, usize, usize, usize); 16] = [
    (1, 3072, 0, 0, 24, 128, 128),   // Inkling's queries: 24 heads of 128
    (1, 1024, 0, 0, 8, 128, 128),    // its keys and values: 8 heads
    (1, 384, 0, 0, 24, 16, 16),      // its position state: 24 heads of 16
    (1, 4096, 0, 0, 128, 32, 32),    // 128 rows of 32: past one tile row, two jobs of 64 tiles
    (5, 1088, 3, 64, 32, 32, 32),    // row 3 from a later tile
    (20, 512, 17, 32, 29, 16, 16),   // row 17 (the second face pair), ending half way into a tile
    (1, 960, 0, 0, 20, 48, 48),      // rows of 48: one and a half tiles
    (2, 2048, 1, 0, 16, 128, 128),   // a later row of a one-tile-row source
    (1, 8192, 0, 0, 16, 256, 512),   // Qwen3.5's queries: each head's first half, the gate beside
    (1, 1024, 0, 32, 30, 16, 32),    // every other face row
    (1, 1536, 0, 0, 8, 48, 176), // rows of 48 at a stride of 176: halves of tiles, tiles skipped
    (4, 2304, 2, 0, 1, 2304, 2304), // one row of a multi-row result: Inkling's mix, row 2 of 4
    (3, 1088, 1, 64, 1, 1008, 1008), // one later row from a later tile, ending half way into one
    (32, 512, 31, 0, 1, 496, 496), // the last row of a tile row (the second face pair)
    (2, 1024, 1, 0, 1, 1024, 1024), // the narrowest row with a packed twin: 32 tiles
    (6, 2112, 5, 64, 1, 2048, 2048), // a twin of two tile rows, from a later tile
];

fn split(
    (_, _, r, c0, rows, w, stride): (usize, usize, usize, usize, usize, usize, usize),
) -> RowSplit {
    RowSplit {
        at: [r, c0],
        rows,
        w,
        stride,
    }
}

/// The repack's mapping: output `(j, y)` from the source's `[r, c0 + j stride + y]`.
fn sources(s: RowSplit) -> Vec<[usize; 2]> {
    (0..s.rows * s.w)
        .map(|f| [s.at[0], s.at[1] + (f / s.w) * s.stride + f % s.w])
        .collect()
}

/// The negative controls a split can show: a row off by one only where there is another row.
fn probes(s: RowSplit) -> Vec<SplitRowProbe> {
    match s.rows {
        1 => vec![SplitRowProbe::HalvesSwapped],
        _ => vec![SplitRowProbe::RowShifted, SplitRowProbe::HalvesSwapped],
    }
}

#[test]
fn a_split_row_is_the_repack_bit_for_bit() {
    with_session(|s| {
        for (n, &case) in CASES.iter().enumerate() {
            let (rows, cols, ..) = case;
            let sp = split(case);
            let what = format!("{sp:?} of [{rows}, {cols}]");
            let dims = [sp.rows, sp.w];
            let map = sources(sp);
            // F32.
            let v = words(n as u64 + 1, rows * cols);
            let host: Vec<u32> = map.iter().map(|&[r, c]| v[r * cols + c]).collect();
            let t = s.upload_bits(&v, rows, cols, Elem::F32).unwrap();
            let want = s.repack(&t, &map, dims).unwrap();
            let want = s.download_bits(&want).unwrap();
            assert_eq!(want, host, "{what}: the repack is the host's layout");
            let got = s.split_row(&t, sp).unwrap();
            assert_eq!([got.rows, got.cols], dims, "{what}");
            let ragged = sp.w % 32 != 0 || sp.rows % 32 != 0;
            assert_eq!(got.pad(), if ragged { Pad::Undefined } else { Pad::Zero });
            assert_eq!(s.download_bits(&got).unwrap(), want, "{what}: F32");
            // One F32 row of at least `PACKED_A_K_TILES` whole tiles carries its packed twin,
            // `pack_row`'s layout of the row word for word; the twin's row shift is caught, the
            // row itself untouched by it.
            let twin = s.packed_twin(&got).cloned();
            let wants_twin = sp.rows == 1 && sp.w % 32 == 0 && sp.w / 32 >= PACKED_A_K_TILES;
            assert_eq!(twin.is_some(), wants_twin, "{what}: a twin");
            if let Some(twin) = twin {
                let packed = s.pack_row(&got).unwrap();
                let packed = s.download_bits(&packed).unwrap();
                assert_eq!(s.download_bits(&twin).unwrap(), packed, "{what}: the twin");
                probe_twin_row_shift(true);
                let bad = s.split_row(&t, sp);
                probe_twin_row_shift(false);
                let bad = bad.unwrap();
                assert_eq!(s.download_bits(&bad).unwrap(), want, "{what}: the row");
                let bad = s.packed_twin(&bad).cloned().unwrap();
                assert_ne!(
                    s.download_bits(&bad).unwrap(),
                    packed,
                    "{what}: the twin's row shift not caught"
                );
            }
            for probe in probes(sp) {
                probe_split_row(probe);
                let bad = s.split_row(&t, sp).unwrap();
                probe_split_row(SplitRowProbe::Off);
                assert_ne!(
                    s.download_bits(&bad).unwrap(),
                    want,
                    "{what}: {probe:?} not caught"
                );
            }
            // BF16: the high halves of the same patterns.
            let h: Vec<u16> = v.iter().map(|&x| (x >> 16) as u16).collect();
            let host: Vec<u16> = map.iter().map(|&[r, c]| h[r * cols + c]).collect();
            let tb = s.upload_bf16(&h, rows, cols).unwrap();
            let want = s.repack_bf16(&tb, &map, dims).unwrap();
            let want = s.download_bf16(&want).unwrap();
            assert_eq!(want, host, "{what}: the BF16 repack is the host's layout");
            let wide = DramTensor::from_bf16(tb.clone(), Pad::Undefined);
            let got = s.split_row(&wide, sp).unwrap();
            assert_eq!(got.elem, Elem::BF16, "{what}");
            assert!(s.packed_twin(&got).is_none(), "{what}: no BF16 twin");
            assert_eq!(
                s.download_bf16(&got.as_bf16().unwrap()).unwrap(),
                want,
                "{what}: BF16"
            );
            for probe in probes(sp) {
                probe_split_row(probe);
                let bad = s.split_row(&wide, sp).unwrap();
                probe_split_row(SplitRowProbe::Off);
                assert_ne!(
                    s.download_bf16(&bad.as_bf16().unwrap()).unwrap(),
                    want,
                    "{what}: BF16 {probe:?} not caught"
                );
            }
        }
    });
}

#[test]
fn rows_of_32_are_the_packed_row_and_what_it_does_not_take_is_refused() {
    with_session(|s| {
        let v = words(9, 4096);
        let t = s.upload_bits(&v, 1, 4096, Elem::F32).unwrap();
        let packed = s.pack_row(&t).unwrap();
        let split = s.split_row(&t, RowSplit::run([0, 0], 128, 32)).unwrap();
        assert_eq!(
            s.download_bits(&split).unwrap(),
            s.download_bits(&packed).unwrap(),
            "w = 32 of a whole row: pack_row's layout"
        );
        let at = |at, rows, w, stride| RowSplit {
            at,
            rows,
            w,
            stride,
        };
        for (sp, why) in [
            (at([0, 0], 512, 8, 8), "rows of 8"),
            (at([0, 16], 32, 32, 32), "a start inside a tile"),
            (at([0, 0], 32, 32, 24), "a stride narrower than w"),
            (at([0, 0], 32, 32, 40), "a stride not a multiple of 16"),
            (at([0, 3072], 16, 128, 128), "past the source"),
            (at([0, 0], 32, 128, 256), "a stride past the source"),
            (at([1, 0], 8, 128, 128), "a row past the source"),
            (at([0, 0], 0, 128, 128), "no rows"),
        ] {
            assert!(s.split_row(&t, sp).is_err(), "{why}");
        }
        let f: Vec<f32> = fractions(3, 1024);
        let x = s.upload(&f, 1, 1024).unwrap();
        let bfp = s
            .bfp_from_f32(&x, tt_kernels::bfp::BfpFormat::Bfp8)
            .unwrap();
        let bfp = DramTensor::from_bfp(bfp);
        assert!(
            s.split_row(&bfp, RowSplit::run([0, 0], 8, 128)).is_err(),
            "a BFP source"
        );
    });
}

// --- On `burn_tt` ----------------------------------------------------------------------------

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

/// A file the forked children write and the test reads, named by the test's own process.
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step312_{name}_{parent}.bin"))
}

fn save(name: &str, rows: &[Vec<u32>]) {
    let mut bytes: Vec<u8> = (rows.len() as u32).to_le_bytes().to_vec();
    for r in rows {
        bytes.extend((r.len() as u32).to_le_bytes());
        bytes.extend(r.iter().flat_map(|w| w.to_le_bytes()));
    }
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<Vec<u32>> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    let words: Vec<u32> = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut at = 1;
    (0..words[0])
        .map(|_| {
            let n = words[at] as usize;
            at += 1 + n;
            words[at - n..at].to_vec()
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn floats<B: burn::tensor::backend::Backend, const D: usize>(t: Tensor<B, D>) -> Vec<u32> {
    bits(&t.into_data().to_vec::<f32>().unwrap())
}

/// `tt_models::inkling`'s `l2_clip`.
fn l2_clip<B: burn::tensor::backend::Backend, const D: usize>(
    x: Tensor<B, D>,
    threshold: f64,
) -> Tensor<B, D> {
    let norm = (x.clone() * x.clone()).sum_dim(D - 1).sqrt();
    x * norm
        .add_scalar(1e-6)
        .recip()
        .mul_scalar(threshold)
        .clamp_max(1.0)
}

fn softcap<B: burn::tensor::backend::Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    x.div_scalar(30.0).tanh().mul_scalar(30.0)
}

/// Head shapes: `(heads, kv heads, head dim, position state width)`.
const SHAPES: [(usize, usize, usize, usize); 2] = [(24, 8, 128, 16), (4, 2, 32, 16)];
const HIDDEN: usize = 64;
/// The head's padded vocabulary and the real one: a ragged prefix of one tile row.
const VOCAB: [usize; 2] = [1024, 1000];

/// A traced entry: its ops' labels and lists, and the units it ran on.
type Entry = (String, String, usize);

/// A toy Inkling attention block's head splits (`Attention::forward`'s q, k, v and position state)
/// and the lm head's narrow and softcap, one decode token, on `Tt` traced: each output's bits and
/// the entries (label, lists).
fn block(
    (hs, kvh, hd, dr): (usize, usize, usize, usize),
    d: &burn_tt::TtDevice,
) -> (Vec<Vec<u32>>, Vec<Entry>) {
    type B = burn_tt::Tt;
    let data = |seed: u64, shape: Vec<usize>| {
        let n = shape.iter().product();
        TensorData::new(fractions(seed, n), shape)
    };
    let x = Tensor::<B, 3>::from_data(data(41, vec![1, 1, HIDDEN]), d);
    let w = |seed, n| Tensor::<B, 2>::from_data(data(seed, vec![HIDDEN, n]), d).unsqueeze::<3>();
    let (wq, wk, wv, wr, wu) = (
        w(42, hs * hd),
        w(43, kvh * hd),
        w(44, kvh * hd),
        w(45, hs * dr),
        w(46, VOCAB[0]),
    );
    let qscale = Tensor::<B, 1>::from_data(data(47, vec![hs * hd]), d);
    let rscale = Tensor::<B, 1>::from_data(data(48, vec![hs * dr]), d);
    let ones = Tensor::<B, 1>::ones([hd], d);
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        let q = x.clone().matmul(wq.clone()) * qscale.clone().reshape([1, 1, hs * hd]);
        let q = l2_clip(q.reshape([1, 1, hs, hd]), 22.63).swap_dims(1, 2);
        let k = l2_clip(x.clone().matmul(wk.clone()).reshape([1, 1, kvh, hd]), 8.0).swap_dims(1, 2);
        let v = x.clone().matmul(wv.clone()).reshape([1, 1, kvh, hd]);
        let v = burn_tt::rms_norm(&v, &ones, 1e-6)
            .expect("the norm on the card")
            .swap_dims(1, 2);
        let rs = x.clone().matmul(wr.clone()) * rscale.clone().reshape([1, 1, hs * dr]);
        let rs = l2_clip(rs.reshape([1, 1, hs, dr]), 4.0);
        let logits = x.clone().matmul(wu.clone()).reshape([1, VOCAB[0]]);
        let head = softcap(logits.narrow(1, 0, VOCAB[1]));
        let mut outs: Vec<_> = [q, k, v, rs]
            .map(|y| burn_tt::resolve_float_tensor(&y.into_primitive().tensor()))
            .to_vec();
        outs.push(burn_tt::resolve_float_tensor(
            &head.into_primitive().tensor(),
        ));
        outs
    })
    .unwrap();
    let entries = trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            let units = o.entries.iter().filter(|r| !r.is_empty()).count();
            (o.label.to_string(), o.what.to_string(), units)
        })
        .collect();
    (
        out.iter().map(|o| bits(o.as_f32().unwrap())).collect(),
        entries,
    )
}

/// `entries` as words, to cross a fork: each label and lists, NUL-separated.
fn entries_words(entries: &[Entry]) -> Vec<u32> {
    entries
        .iter()
        .flat_map(|(l, w, _)| l.bytes().chain([0]).chain(w.bytes()).chain([0]))
        .map(u32::from)
        .collect()
}

fn entries_of(w: &[u32]) -> Vec<(String, String)> {
    let s = String::from_utf8(w.iter().map(|&b| b as u8).collect()).unwrap();
    let parts: Vec<&str> = s.split('\0').collect();
    parts
        .chunks(2)
        .filter(|p| p.len() == 2)
        .map(|p| (p[0].to_string(), p[1].to_string()))
        .collect()
}

/// Each entry's ops, in order: its labels and lists, `" + "`-joined, paired.
fn ops_of(entries: &[(String, String)]) -> Vec<(String, String)> {
    entries
        .iter()
        .flat_map(|(l, w)| {
            let (l, w): (Vec<&str>, Vec<&str>) =
                (l.split(" + ").collect(), w.split(" + ").collect());
            assert_eq!(l.len(), w.len(), "an entry's labels and lists: {l:?} {w:?}");
            l.into_iter()
                .zip(w)
                .map(|(l, w)| (l.to_string(), w.to_string()))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn count(entries: &[(String, String)], what: &str) -> usize {
    entries.iter().map(|(_, w)| w.matches(what).count()).sum()
}

#[test]
fn the_attention_block_traces_the_same_ops_with_split_rows() {
    let _ = saved("");
    for shape in SHAPES {
        // The old path (`set_split_row(false)`), in a process of its own.
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_split_row(false);
            let (outs, entries) = block(shape, &d);
            let mut rows = outs;
            rows.push(entries_words(&entries));
            save("block_off", &rows);
        });
        let off = load("block_off");
        tt_tests::burn_device::with_device(device_config(), |d| {
            let (outs, entries) = block(shape, &d);
            let what = format!("{shape:?}");
            assert_eq!(&off[..5], &outs[..], "{what}: the bits");
            let old = entries_of(&off[5]);
            let new: Vec<(String, String)> = entries
                .iter()
                .map(|(l, w, _)| (l.clone(), w.clone()))
                .collect();
            assert!(
                new.iter().any(|(l, _)| l.contains("tt_l2_clip")),
                "{what}: the L2 clips fused, in {new:#?}"
            );
            // Four head splits (q, k, v, the position state) moved as rows, nothing repacked.
            assert_eq!(count(&new, "split row"), 4, "{what}: {new:#?}");
            assert_eq!(count(&new, "native repack"), 0, "{what}: {new:#?}");
            assert_eq!(count(&old, "native repack"), 5, "{what}: {old:#?}");
            // The ops (each entry's labels and lists, in order) with the knob off, each head
            // split's repack a split row and the narrow's repack gone, are the ops with it on. The
            // entries they fall in may differ: a split row dealt as the product before it (both
            // spread by tiles over the same units) reads no other unit's writes, so the barrier
            // between them goes (`tt_kernels::barriers`), and its entry joins the product's.
            let mut seen = 0;
            let old_ops: Vec<(String, String)> = ops_of(&old)
                .into_iter()
                .filter_map(|(l, w)| match w.as_str() {
                    "native repack" => {
                        seen += 1;
                        // The fifth repack is the narrow's: the read view makes no entry.
                        (seen <= 4).then(|| (l, "split row".to_string()))
                    }
                    _ => Some((l, w)),
                })
                .collect();
            assert_eq!(seen, 5, "{what}: {old:#?}");
            assert_eq!(
                old_ops,
                ops_of(&new),
                "{what}: the ops with the split off (left, repacks mapped) and on"
            );
            assert!(new.len() < old.len(), "{what}: fewer entries");
            let splits: Vec<usize> = entries
                .iter()
                .filter(|(_, w, _)| w.contains("split row"))
                .map(|(.., u)| *u)
                .collect();
            println!(
                "MEASURE split rows: {what}: {} entries traced with the split on, {} off; \
                 split rows on {splits:?} units",
                new.len(),
                old.len()
            );
        });
    }
}

/// A row on the card (computed there, so nothing is read back from a host copy), its prefix
/// narrowed, then a softcap and a product reading the prefix as `A` (whose `K` padding the product
/// needs zero), eagerly on `TtBackend`: `[parent, softcap, product]` bits.
fn prefix_uses(d: &burn_tt::TtDevice) -> Vec<Vec<u32>> {
    type B = burn_tt::TtBackend;
    let (n, m) = (128, 100);
    let a = Tensor::<B, 2>::from_data(TensorData::new(fractions(51, n), [1, n]), d);
    let b = Tensor::<B, 2>::from_data(TensorData::new(fractions(52, n), [1, n]), d);
    let w = Tensor::<B, 2>::from_data(TensorData::new(fractions(53, m * 32), [m, 32]), d);
    let x = a + b;
    let prefix = x.clone().narrow(1, 0, m);
    let capped = softcap(prefix.clone());
    let product = prefix.matmul(w);
    let (capped, product) = (floats(capped), floats(product));
    vec![floats(x), capped, product]
}

#[test]
fn a_prefix_is_a_view_repaired_on_a_copy() {
    let _ = saved("");
    tt_tests::burn_device::with_device(device_config(), |d| {
        burn_tt::set_split_row(false);
        save("prefix_off", &prefix_uses(&d));
    });
    let off = load("prefix_off");
    tt_tests::burn_device::with_device(device_config(), |d| {
        let before = burn_tt::tensor_traffic();
        let on = prefix_uses(&d);
        let moved = burn_tt::tensor_traffic() - before;
        assert_eq!(
            moved.downloads, 3,
            "only the three results read back: {moved:?}"
        );
        assert_eq!(
            on, off,
            "the parent, the chain and the product, with the view as the copy"
        );
    });
    // The control: repaired in place, the view's padding is the parent's columns 100..128.
    tt_tests::burn_device::with_device(device_config(), |d| {
        tt_kernels::session::probe_repair_views_in_place(true);
        let probed = prefix_uses(&d);
        tt_kernels::session::probe_repair_views_in_place(false);
        assert_eq!(probed[0][..100], off[0][..100], "the parent's own columns");
        assert_ne!(
            probed[0], off[0],
            "the parent's tail written by an in-place repair"
        );
        assert!(
            probed[0][100..].iter().all(|&w| w == 0),
            "the tail zeroed: {:?}",
            &probed[0][100..]
        );
    });
}

/// `(rows of the result, hidden)`: Inkling's attention residual's four mixes (`mixed`, `[1, t, nq,
/// h]` at one token) and a toy's three.
const MIXES: [(usize, usize); 2] = [(4, 2304), (3, 64)];

/// A product's `[nq, h]` result on the card viewed as `[1, 1, nq, h]`, each row narrowed out
/// (`tt_models::inkling`'s `attention_residual`, `mixed.narrow(2, q, 1).reshape([1, t, h])`) and
/// normed (`burn_tt::rms_norm`), traced on `Tt`: each norm's bits and the entries.
fn mix_rows((nq, h): (usize, usize), d: &burn_tt::TtDevice) -> (Vec<Vec<u32>>, Vec<Entry>) {
    type B = burn_tt::Tt;
    let k = 32;
    let a = Tensor::<B, 2>::from_data(TensorData::new(fractions(61, nq * k), [nq, k]), d);
    let b = Tensor::<B, 2>::from_data(TensorData::new(fractions(62, k * h), [k, h]), d);
    let ones = Tensor::<B, 1>::ones([h], d);
    let input = burn_tt::resolve_float_tensor(&a.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        let mixed = a.clone().matmul(b.clone()).reshape([1, 1, nq, h]);
        (0..nq)
            .map(|q| {
                let row = mixed.clone().narrow(2, q, 1).reshape([1, 1, h]);
                let y = burn_tt::rms_norm(&row, &ones, 1e-6).expect("the norm on the card");
                burn_tt::resolve_float_tensor(&y.into_primitive().tensor())
            })
            .collect()
    })
    .unwrap();
    let entries = trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            let units = o.entries.iter().filter(|r| !r.is_empty()).count();
            (o.label.to_string(), o.what.to_string(), units)
        })
        .collect();
    (
        out.iter().map(|o| bits(o.as_f32().unwrap())).collect(),
        entries,
    )
}

/// Slice 2 (`docs/plans/inkling-codesign-loop/slice-2-norm-rows.md`): each row of a multi-row
/// result read by a norm is a moved row (`split row`, rows 1..) or a read view (row 0), not a
/// per-element `native repack`; the norms' bits are the repack's (`set_split_row(false)`, the old
/// path, in a process of its own), word for word.
#[test]
fn a_row_of_a_mix_is_a_moved_row() {
    let _ = saved("");
    for mix in MIXES {
        let (nq, _) = mix;
        tt_tests::burn_device::with_device(device_config(), |d| {
            burn_tt::set_split_row(false);
            let (outs, entries) = mix_rows(mix, &d);
            let mut rows = outs;
            rows.push(entries_words(&entries));
            save("mix_off", &rows);
        });
        let off = load("mix_off");
        tt_tests::burn_device::with_device(device_config(), |d| {
            let (outs, entries) = mix_rows(mix, &d);
            let what = format!("{mix:?}");
            assert_eq!(&off[..nq], &outs[..], "{what}: the norms' bits");
            let old = entries_of(&off[nq]);
            let new: Vec<(String, String)> = entries
                .iter()
                .map(|(l, w, _)| (l.clone(), w.clone()))
                .collect();
            assert_eq!(count(&old, "native repack"), nq, "{what}: {old:#?}");
            assert_eq!(count(&new, "native repack"), 0, "{what}: {new:#?}");
            assert_eq!(count(&new, "split row"), nq - 1, "{what}: {new:#?}");
            // Each moved row carries its twin, as each repack did: the norms pack no more rows
            // than with the repacks, but row 0's (a read view, no twin) where the width has one.
            let row0 = usize::from(mix.1 / 32 >= PACKED_A_K_TILES);
            assert_eq!(
                count(&new, "packed row"),
                count(&old, "packed row") + row0,
                "{what}: {new:#?} against {old:#?}"
            );
            println!(
                "MEASURE mix rows: {what}: {} entries traced with the split on, {} off; packed rows \
                 {} on, {} off",
                new.len(),
                old.len(),
                count(&new, "packed row"),
                count(&old, "packed row")
            );
        });
    }
}
