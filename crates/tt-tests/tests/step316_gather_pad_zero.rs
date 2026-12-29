//! (`docs/learnings/performance-log.md`) **A row gather's padding rows zeroed and declared zero**
//! (`tt_kernels::tensor::gather_pad_zero`, on by default; `set_gather_pad_zero` for the A/B). A ragged row gather
//! (`Session::gather_rows`: the stacked states of Inkling's attention residual mix, Qwen4's
//! hyper-connections' read) left the rows past its last as the staging slot held them
//! (`Pad::Undefined`), so each product whose `K` is the gathered rows (`softmax(q S^T) S`) refilled
//! them first (`Session::meet`, a `fill-pad list` entry). Now each edge tile's padding rows are
//! read, as two or three contiguous ranges, from the session's kept zero row, and the output is
//! declared `Pad::Zero`.
//!
//! The claims, on ttsim (eight units, both of the gather's paths: whole tiles built in staging
//! slots, and rows dealt when there are fewer tiles than units):
//! - **The claim is honest.** For ragged row counts (padding rows from 1 to 31: below and above
//!   a face's 16), several widths (one ragged), two sources and repeated rows, the output's
//!   `pad()` is `Pad::Zero` and every padding datum of its raw tiles is zero; its real rows are
//!   the host's selection bit for bit.
//! - **Its readers are the old path's bits and Flex's.** The products with `K` = the gathered rows
//!   (`P S`, and the Gram product `S^T S`) and a sum over the rows equal the same with the knob
//!   off (padding refilled by `meet`) and `burn-flex` bit for bit (small nonzero integers: every
//!   sum exact). With the knob on `P S` queues no refill (transfer packets counted, MEASURE).
//! - **Traced, no refill of `S`.** A toy of Inkling's residual mix (`attention_residual` over 3
//!   and 5 states, `burn_tt::Tt` traced) refills `S` before `P S` with the knob off (a `fill-pad
//!   list`, on ttsim's twelve units merged into `P S`'s entry; on the card's 64 against 72 units
//!   mostly an entry of its own) and not with it on: one refill fewer, `P`'s own (the softmax's)
//!   left; its bits equal `TtBackend` eagerly and the knob off.
//! - **Laid out by its shape alone.** A source claimed undefined leaves the claim undefined
//!   along a ragged width, but the padding rows are zeroed all the same (over dirtied slots), so
//!   every run of a step lays the gather out alike, as a planned capture's second run must (laid
//!   out by the claims, `step318_short_conv`'s composed window at 40 columns was refused).
//! - **Negative control.** The zeros not read (`tensor::probe_gather_pad_skip`) while the output
//!   still claims `Pad::Zero`, over dirtied staging and GDDR slots (threes): the padding is not
//!   zero and `S^T S` is wrong. (`P S` is not: `P`'s zero padding along `K` hides any dirt in
//!   `S`'s on ttsim, infinities and NaNs included, so its refill only ever mattered for `S^T S`
//!   and the like, and for silicon's `0 * inf`, which this gate does not rely on.)

#![cfg(not(feature = "silicon"))]

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::Operand;
use tt_kernels::tensor::{self, DramTensor, Pad};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// Small nonzero integers: every product and sum below is exact in FP32 (and TF32), whatever the
/// order, and no product is a zero whose sign a sum over zero padding would change (the Matrix
/// Unit sums whole tiles: `-0 + 0` is `+0`, where Flex's one-term sum keeps `-0`).
fn ints(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match ((i * 7 + seed * 13) % 8) as i32 - 4 {
            v if v >= 0 => (v + 1) as f32,
            v => v as f32,
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn flex(v: &[f32], r: usize, c: usize) -> Tensor<Flex, 2> {
    Tensor::from_data(TensorData::new(v.to_vec(), [r, c]), &FlexDevice)
}

fn flex_values<const D: usize>(t: Tensor<Flex, D>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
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

const UNITS: usize = 8;

/// `(rows, cols)`: whole tiles built in slots where the output has at least `UNITS` tiles, rows
/// dealt below. Padding rows 27, 11, 3, 31 (n = 1), 15 and 7; a ragged width.
const CASES: [(usize, usize); 7] = [
    (5, 288),
    (21, 256),
    (37, 320),
    (13, 300),
    (1, 64),
    (17, 96),
    (25, 128),
];

fn dealt(rows: usize, cols: usize) -> bool {
    rows.div_ceil(32) * cols.div_ceil(32) < UNITS
}

/// The rows a case gathers: from two sources, some repeated, in no order.
fn selection(rows: usize) -> Vec<(usize, usize)> {
    (0..rows).map(|i| (i % 2, (i * 5 + 3) % 40)).collect()
}

/// The host's gather of `sources` (`[40, cols]` each).
fn host_gather(sources: &[Vec<f32>], rows: &[(usize, usize)], cols: usize) -> Vec<f32> {
    rows.iter()
        .flat_map(|&(k, r)| sources[k][r * cols..(r + 1) * cols].iter().copied())
        .collect()
}

fn download(s: &mut Session<LibTtsim<'_>>, t: &DramTensor) -> Vec<f32> {
    s.download(t).unwrap()
}

/// Every padding datum of `t`'s raw tiles (past its last row or column).
fn padding(s: &mut Session<LibTtsim<'_>>, t: &DramTensor) -> Vec<f32> {
    let raw = s.download_padded(t).unwrap();
    let w = t.cols.div_ceil(32) * 32;
    raw.chunks(w)
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .filter(move |&(c, _)| r >= t.rows || c >= t.cols)
                .map(|(_, &v)| v)
        })
        .collect()
}

/// `p g`, or `g^T g` (`p` `None`): `K` the gathered rows either way. The Gram product reads
/// `g`'s padding on both sides of `K`, where no zero on the other side hides dirt.
fn product(
    s: &mut Session<LibTtsim<'_>>,
    p: Option<&DramTensor>,
    g: &DramTensor,
) -> (Vec<f32>, u64) {
    let before = s.dataflow_stats().transfer_packets;
    let y = s
        .matmul_dram(
            Operand::new(p.unwrap_or(g), p.is_none()),
            g,
            (SrcRoute::Tf32FromFp32, Fidelity::HiFi4),
            1 << 40,
        )
        .unwrap();
    let packets = s.dataflow_stats().transfer_packets - before;
    let v = download(s, &y);
    s.free(y).unwrap();
    (v, packets)
}

fn sum_rows(s: &mut Session<LibTtsim<'_>>, g: &DramTensor) -> Vec<f32> {
    let y = s.sum_rows(g).unwrap();
    let v = download(s, &y);
    s.free(y).unwrap();
    v
}

const M: usize = 4;

/// The claim, the readers' bits against the old path and Flex, the refill gone.
#[test]
fn ragged_gathers_declare_and_hold_zero_padding() {
    with_session(|s| {
        for (case, &(rows, cols)) in CASES.iter().enumerate() {
            let what = format!(
                "[{rows}, {cols}] ({})",
                if dealt(rows, cols) {
                    "rows dealt"
                } else {
                    "whole tiles"
                }
            );
            let host: Vec<Vec<f32>> = (0..2).map(|k| ints(case * 2 + k, 40 * cols)).collect();
            let sources: Vec<DramTensor> = host
                .iter()
                .map(|v| s.upload(v, 40, cols).unwrap())
                .collect();
            let refs: Vec<&DramTensor> = sources.iter().collect();
            let sel = selection(rows);
            let want = host_gather(&host, &sel, cols);
            let pv = ints(case + 50, M * rows);
            let p = s.upload(&pv, M, rows).unwrap();

            // The old path: padding undefined, refilled before the product.
            tensor::set_gather_pad_zero(false);
            let old = s.gather_rows(&refs, &sel, cols).unwrap();
            assert_eq!(old.pad(), Pad::Undefined, "{what}: the old claim");
            assert_eq!(bits(&download(s, &old)), bits(&want), "{what}: old rows");
            let (old_product, old_packets) = product(s, Some(&p), &old);
            let (old_gram, _) = product(s, None, &old);
            let old_sum = sum_rows(s, &old);
            s.free(old).unwrap();

            tensor::set_gather_pad_zero(true);
            let g = s.gather_rows(&refs, &sel, cols).unwrap();
            assert_eq!(g.pad(), Pad::Zero, "{what}: declared zero");
            assert_eq!(bits(&download(s, &g)), bits(&want), "{what}: rows");
            let pad = padding(s, &g);
            assert!(
                pad.iter().all(|&v| v == 0.0),
                "{what}: a padding datum not zero: {:?}",
                pad.iter().find(|&&v| v != 0.0)
            );
            let (got_product, packets) = product(s, Some(&p), &g);
            let (got_gram, _) = product(s, None, &g);
            let got_sum = sum_rows(s, &g);
            s.free(g).unwrap();

            let flex_product = flex_values(flex(&pv, M, rows).matmul(flex(&want, rows, cols)));
            let flex_sum = flex_values(flex(&want, rows, cols).sum_dim(0));
            let flex_gram = flex_values(
                flex(&want, rows, cols)
                    .transpose()
                    .matmul(flex(&want, rows, cols)),
            );
            assert_eq!(bits(&got_gram), bits(&old_gram), "{what}: S^T S, old path");
            assert_eq!(bits(&got_gram), bits(&flex_gram), "{what}: S^T S, Flex");
            assert_eq!(
                bits(&got_product),
                bits(&old_product),
                "{what}: P S, old path"
            );
            assert_eq!(bits(&got_product), bits(&flex_product), "{what}: P S, Flex");
            assert_eq!(
                bits(&got_sum),
                bits(&old_sum),
                "{what}: sum over rows, old path"
            );
            assert_eq!(
                bits(&got_sum),
                bits(&flex_sum),
                "{what}: sum over rows, Flex"
            );
            println!(
                "MEASURE gather pad zero: {what}: P S queued {packets} transfer packets \
                 ({old_packets} with the padding refilled); bit for bit the old path and Flex"
            );
            assert!(
                packets < old_packets,
                "{what}: the product refills nothing ({packets} against {old_packets})"
            );
            s.free(p).unwrap();
            for t in sources {
                s.free(t).unwrap();
            }
        }
    });
}

/// Whole rows: nothing to zero, the claim the sources' as before; a hole keeps it undefined.
#[test]
fn whole_tiles_and_holes_keep_their_claims() {
    with_session(|s| {
        tensor::set_gather_pad_zero(true);
        let cols = 96;
        let host = ints(3, 40 * cols);
        let src = s.upload(&host, 40, cols).unwrap();
        let whole: Vec<_> = (0..32).map(|i| (0, (i * 3) % 40)).collect();
        let g = s.gather_rows(&[&src], &whole, cols).unwrap();
        assert_eq!(g.pad(), Pad::Zero, "whole tiles");
        s.free(g).unwrap();
        let mut holed: Vec<_> = (0..7).map(|i| (0, i)).collect();
        holed[3] = (tensor::GATHER_HOLE, 0);
        let g = s.gather_rows(&[&src], &holed, cols).unwrap();
        assert_eq!(g.pad(), Pad::Undefined, "a hole is no zero row");
        s.free(g).unwrap();
        s.free(src).unwrap();
    });
}

/// The padding rows zeroed by the shape alone: a source claimed undefined (a step's state after
/// the step wrote it) leaves the output's claim undefined along a ragged width, but its padding
/// rows are read from the zero row as with every source claimed zero, so the gather is laid out
/// alike either way. A planned capture's second run of a step needs that: laid out by the claims,
/// the composed short convolution's window (`step318_short_conv`, 40 columns) was refused.
#[test]
fn padding_rows_are_zeroed_whatever_the_sources_claim() {
    with_session(|s| {
        tensor::set_gather_pad_zero(true);
        for &(rows, cols) in &[(13, 300), (5, 40)] {
            let what = format!(
                "[{rows}, {cols}] ({})",
                if dealt(rows, cols) {
                    "rows dealt"
                } else {
                    "whole tiles"
                }
            );
            let host = ints(5, 40 * cols);
            let src = s.upload(&host, 40, cols).unwrap();
            let sel: Vec<_> = (0..rows).map(|i| (0, (i * 7) % 40)).collect();
            // Claimed zero: the zero row made, the claim zero.
            let g = s.gather_rows(&[&src], &sel, cols).unwrap();
            assert_eq!(g.pad(), Pad::Zero, "{what}: every source claimed zero");
            s.free(g).unwrap();
            // Dirt where the next gather builds or writes its tiles, as the negative control's.
            let whole = rows.div_ceil(32) * 32;
            let dirty = s.upload(&vec![3.0; whole * cols], whole, cols).unwrap();
            let all: Vec<_> = (0..whole).map(|i| (0, i)).collect();
            let dirt = s.gather_rows(&[&dirty], &all, cols).unwrap();
            s.free(dirt).unwrap();
            let freed = s.upload(&vec![3.0; whole * cols], whole, cols).unwrap();
            s.free(freed).unwrap();
            // Claimed undefined (its padding holds zeros all the same: a claim errs safe).
            src.set_pad(Pad::Undefined);
            let g = s.gather_rows(&[&src], &sel, cols).unwrap();
            assert_eq!(
                g.pad(),
                Pad::Undefined,
                "{what}: a source's columns' padding claimed undefined"
            );
            let want = host_gather(std::slice::from_ref(&host), &sel, cols);
            assert_eq!(bits(&download(s, &g)), bits(&want), "{what}: rows");
            let raw = s.download_padded(&g).unwrap();
            let w = cols.div_ceil(32) * 32;
            let pad_rows = &raw[rows * w..];
            assert!(
                pad_rows.iter().all(|&v| v == 0.0),
                "{what}: the padding rows zeroed whatever the claim"
            );
            for t in [g, dirty, src] {
                s.free(t).unwrap();
            }
        }
    });
}

/// The zeros not read, the claim kept: dirt in the padding, a wrong product.
#[test]
fn negative_control_unzeroed_padding_breaks_the_product() {
    with_session(|s| {
        tensor::set_gather_pad_zero(true);
        for &(rows, cols) in &[(5, 288), (17, 96)] {
            let what = format!(
                "[{rows}, {cols}] ({})",
                if dealt(rows, cols) {
                    "rows dealt"
                } else {
                    "whole tiles"
                }
            );
            let whole = rows.div_ceil(32) * 32;
            let host = ints(7, 40 * cols);
            let src = s.upload(&host, 40, cols).unwrap();
            let sel: Vec<_> = (0..rows).map(|i| (0, (i * 3) % 40)).collect();
            // The kept zero row made first: its making (`metadata`) writes zero tiles through
            // the staging slots the dirt below must stay in.
            let warm = s.gather_rows(&[&src], &sel, cols).unwrap();
            s.free(warm).unwrap();
            // Dirt where the gather will build or write its tiles: its staging slots (a
            // gather of whole tiles of the same grid) and, freed, the GDDR slots it will take.
            let dirty = s.upload(&vec![3.0; whole * cols], whole, cols).unwrap();
            let all: Vec<_> = (0..whole).map(|i| (0, i)).collect();
            let dirt = s.gather_rows(&[&dirty], &all, cols).unwrap();
            s.free(dirt).unwrap();
            let freed = s.upload(&vec![3.0; whole * cols], whole, cols).unwrap();
            s.free(freed).unwrap();

            let want = host_gather(std::slice::from_ref(&host), &sel, cols);
            tensor::probe_gather_pad_skip(true);
            let g = s.gather_rows(&[&src], &sel, cols).unwrap();
            tensor::probe_gather_pad_skip(false);
            assert_eq!(g.pad(), Pad::Zero, "{what}: the probe still claims zero");
            assert_eq!(bits(&download(s, &g)), bits(&want), "{what}: rows");
            let pad = padding(s, &g);
            assert!(
                pad.contains(&3.0),
                "{what}: the control left no dirt to find"
            );
            let (got, _) = product(s, None, &g);
            let fw = flex(&want, rows, cols);
            let flex_gram = flex_values(fw.clone().transpose().matmul(fw));
            assert_ne!(
                bits(&got),
                bits(&flex_gram),
                "{what}: the control must break S^T S"
            );
            println!(
                "MEASURE gather pad zero: negative control {what}: padding dirty, S^T S wrong"
            );
            s.free(g).unwrap();
            for t in [dirty, src] {
                s.free(t).unwrap();
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// A toy of Inkling's residual mix on `Tt`, traced, against `TtBackend` eagerly.

const H: usize = 1024;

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
        .join(format!("step316_{name}_{parent}.bin"))
}

fn save(name: &str, rows: &[Vec<u32>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flat_map(|r| {
            (r.len() as u32)
                .to_le_bytes()
                .into_iter()
                .chain(r.iter().flat_map(|w| w.to_le_bytes()))
        })
        .collect();
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<Vec<u32>> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    let words: Vec<u32> = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut rows = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let n = words[at] as usize;
        rows.push(words[at + 1..at + 1 + n].to_vec());
        at += 1 + n;
    }
    rows
}

fn param<B: burn::tensor::backend::Backend, const D: usize>(
    seed: u64,
    shape: [usize; D],
    d: &B::Device,
) -> Tensor<B, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(tt_tests::tp::fractions(seed, n), shape), d)
}

/// The residual mix over `n` states made in the step (`x` scaled), with a constant query.
fn mix<B: burn::tensor::backend::Backend>(
    n: usize,
    x: Tensor<B, 3>,
    d: &B::Device,
) -> Tensor<B, 3> {
    let query = param::<B, 2>(110, [1, H], d);
    let mut states: Vec<_> = (0..n - 1)
        .map(|j| x.clone() * param::<B, 1>(100 + j as u64, [H], d).unsqueeze())
        .collect();
    states.push(x);
    tt_models::inkling::attention_residual(query, &states).remove(0)
}

fn eager_bits<B: burn::tensor::backend::Backend>(y: Tensor<B, 3>) -> Vec<u32> {
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// The mix over `n` states captured on `Tt`: its bits, and each entry's description.
fn traced(n: usize, d: &burn_tt::TtDevice) -> (Vec<u32>, Vec<String>) {
    type B = burn_tt::Tt;
    let x = param::<B, 3>(150, [1, 1, H], d);
    // Run eagerly first: the parameters resident before the capture, as a loaded model's.
    let _ = eager_bits(mix(n, x.clone(), d));
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        vec![burn_tt::resolve_float_tensor(
            &mix(n, x.clone(), d).into_primitive().tensor(),
        )]
    })
    .unwrap();
    let entries = trace
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            let parts: Vec<&str> = o.desc.parts.iter().map(|p| p.name).collect();
            let name = if parts.is_empty() {
                o.desc.name.to_string()
            } else {
                parts.join("+")
            };
            format!("{} [{name}]", o.what)
        })
        .collect();
    (bits(out[0].as_f32().unwrap()), entries)
}

/// Padding refills (`fill-pad list` transfers), alone or merged into another entry.
fn refills(entries: &[String]) -> usize {
    entries.iter().map(|w| w.matches("fill-pad").count()).sum()
}

/// The entry of the mix's last product, `P S`: the last that runs a product.
fn last_product(entries: &[String]) -> &str {
    entries
        .iter()
        .rev()
        .find(|w| w.contains("matmul"))
        .map_or("", |w| w.as_str())
}

#[test]
fn toy_residual_mix_traces_no_refill() {
    let _ = saved("");
    for n in [3, 5] {
        tt_tests::burn_device::with_device(device_config(), |d| {
            tensor::set_gather_pad_zero(false);
            let (got, entries) = traced(n, &d);
            for w in &entries {
                println!("  old {w}");
            }
            assert!(
                last_product(&entries).contains("fill-pad"),
                "n = {n}: the old path refills S before P S: {entries:?}"
            );
            save(
                "old",
                &[got, vec![entries.len() as u32, refills(&entries) as u32]],
            );
        });
        let old = load("old");
        tt_tests::burn_device::with_device(device_config(), |d| {
            tensor::set_gather_pad_zero(true);
            let want = {
                type B = burn_tt::TtBackend;
                eager_bits(mix(n, param::<B, 3>(150, [1, 1, H], &d), &d))
            };
            assert!(want.iter().any(|&w| w != 0), "n = {n}: a result");
            let (got, entries) = traced(n, &d);
            for w in &entries {
                println!("  new {w}");
            }
            let (old_entries, old_refills) = (old[1][0] as usize, old[1][1] as usize);
            let refilled = refills(&entries);
            println!(
                "MEASURE gather pad zero: residual mix over {n} states: {} entries traced \
                 ({old_entries} with the knob off), {refilled} padding refills ({old_refills}: \
                 S's before P S gone; P's own, the softmax's, stays); bit for bit TtBackend and \
                 the knob off",
                entries.len()
            );
            assert_eq!(got, want, "n = {n}: Tt traced against TtBackend");
            assert_eq!(old[0], want, "n = {n}: Tt traced, knob off");
            assert_eq!(
                refilled + 1,
                old_refills,
                "n = {n}: S's refill gone: {entries:?}"
            );
            assert!(
                !last_product(&entries).contains("fill-pad"),
                "n = {n}: P S refills S: {entries:?}"
            );
            assert!(entries.len() <= old_entries, "n = {n}: no more entries");
        });
    }
}
