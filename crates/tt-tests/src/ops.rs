//! What the gates of a `Session` do beside the op they test.

use tt_device::tlb::WindowKind;
use tt_isa::dm::{credit_word, CREDIT_WORDS};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Session;
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::SfpuOp;
use tt_kernels::tensor::{DramTensor, Eltwise, Layout};

use crate::data::unit_floats;
use crate::harness::BUDGET;

/// An element-wise op without scalars.
pub fn op(kind: SfpuOp) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// `a @ b` in F32 at HiFi4.
pub fn matmul<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> DramTensor {
    s.matmul_dram(a, b, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4), BUDGET)
        .expect("a matmul")
}

/// The values of an F32 result, or of a BF16 one each widened.
pub fn download_as_f32<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<f32> {
    match t.as_bf16() {
        Some(t) => {
            let v = s.download_bf16(&t).expect("a BF16 download");
            let wide = |h: u16| f32::from_bits(u32::from(h) << 16);
            v.into_iter().map(wide).collect()
        }
        None => s.download(t).expect("a download"),
    }
}

/// A result's datums as 32-bit patterns: FP32 slots as they are; a BF16 result packed in BF16
/// slots (silicon's `Out::Bf16`, which `download_bits` refuses) by its own transfer, each
/// pattern widened exactly (`<< 16`), so the comparison stays bit for bit.
pub fn download_words<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    match s.download_bits(t) {
        Ok(v) => v,
        Err(_) => {
            let packed = t.as_bf16().expect("a result in BF16 slots");
            let v = s.download_bf16(&packed).expect("a BF16 download");
            v.into_iter().map(|h| u32::from(h) << 16).collect()
        }
    }
}

/// `[rows, cols]` from `seed` stored in `format`, laid as `layout` (by column where it fills
/// every channel's region).
pub fn weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    seed: u64,
    [rows, cols]: [usize; 2],
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    s.set_column_weights(layout == Layout::ByColumn)
        .expect("the layout of the next weight");
    let v = unit_floats(seed, rows * cols);
    let w = if format == TileFormat::FP32 {
        s.upload(&v, rows, cols).expect("GDDR for an upload")
    } else if format == TileFormat::BF16 {
        let half: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        s.upload_bf16_weight(&half, rows, cols)
            .expect("GDDR for a weight")
    } else {
        let f = s.upload(&v, rows, cols).expect("GDDR for an upload");
        let w = s
            .store_bfp(&f, BfpFormat::of(format).expect("a BFP format"))
            .expect("a weight stored in the format");
        s.free(f).expect("the tensor is alive");
        w
    };
    s.set_column_weights(false)
        .expect("the layout of the next weight");
    w
}

/// Ops over `[32, cols]` of NaN on the units the next op runs on: their slots and `Dst` rows
/// hold NaN when it starts.
pub fn leave_nan<T: tt_device::Transport>(s: &mut Session<T>, cols: usize) {
    let nan = s
        .upload(&vec![f32::NAN; 32 * cols], 32, cols)
        .expect("GDDR for an upload");
    let col = s
        .upload(&[f32::NAN; 32], 32, 1)
        .expect("GDDR for an upload");
    let a = s
        .eltwise(op(kind::ADD), &nan, Some(&nan))
        .expect("an element-wise op");
    let b = s
        .eltwise(op(kind_sfpu::DIV), &nan, Some(&col))
        .expect("an element-wise op");
    for t in [nan, col, a, b] {
        s.free(t).expect("the tensor is alive");
    }
}

/// A layer's forward pass: matmul, add a row, relu, matmul.
pub fn relu_layer<T: tt_device::Transport>(s: &mut Session<T>, w: &[DramTensor; 4]) -> DramTensor {
    let [x, w1, b1, w2] = w;
    let h = matmul(s, x, w1);
    let hb = s
        .eltwise(op(kind::ADD_ROW), &h, Some(b1))
        .expect("an element-wise op");
    let r = s
        .eltwise(op(kind::RELU), &hb, None)
        .expect("an element-wise op");
    let y = matmul(s, &r, w2);
    for t in [h, hb, r] {
        s.free(t).expect("the tensor is alive");
    }
    y
}

/// `x @ w0`, a scale, `@ w1`, a relu, `@ w2`.
pub fn scaled_layers<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
) -> DramTensor {
    let mm = |s: &mut Session<T>, a: &DramTensor, b: &DramTensor| {
        s.matmul_dram(a, b, (SrcRoute::Tf32FromFp32, Fidelity::HiFi4), 1 << 40)
            .expect("a matmul")
    };
    let ew = |s: &mut Session<T>, kind, scalar, a: &DramTensor| {
        s.eltwise(
            Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            },
            a,
            None,
        )
        .expect("an element-wise op")
    };
    let h = mm(s, x, &w[0]);
    let hs = ew(s, kind::MUL_SCALAR, 0.5, &h);
    let g = mm(s, &hs, &w[1]);
    let gr = ew(s, kind::RELU, 0.0, &g);
    let y = mm(s, &gr, &w[2]);
    for t in [h, hs, g, gr] {
        s.free(t).expect("the tensor is alive");
    }
    y
}

/// The distinct programs (by content hash) each unit's cache placed while `f` ran, and their
/// bytes (a cache slot is 16-byte aligned).
pub fn programs_placed<T: tt_device::Transport>(
    s: &mut Session<T>,
    f: impl FnOnce(&mut Session<T>),
) -> Vec<std::collections::BTreeMap<u64, u64>> {
    use tt_kernels::program_cache::Event;
    let _ = s.take_program_log();
    s.set_program_log(true);
    f(s);
    // Taken before logging stops: stopping drops what was recorded.
    let log = s.take_program_log();
    s.set_program_log(false);
    log.into_iter()
        .map(|events| {
            events
                .into_iter()
                .filter_map(|e| match e {
                    Event::Place { hash, words, .. } => {
                        Some((hash, (u64::from(words) * 4).next_multiple_of(16)))
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

/// Every unit's op-level credit words.
pub fn credit_words<T: tt_device::Transport>(
    s: &mut Session<T>,
) -> Vec<[u32; CREDIT_WORDS as usize]> {
    s.sync().expect("the card finishes its queue");
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(WindowKind::TwoMib).expect("a free window");
    let words = tiles
        .iter()
        .map(|&t| {
            std::array::from_fn(|i| {
                d.read32(&w, t, u64::from(credit_word(i as u32)))
                    .expect("a read of the tile's L1")
            })
        })
        .collect();
    d.free_window(w);
    words
}

/// `copies` calls' traced replays: the fastest of nine synced ones, us. Not the median: some replays
/// of any short trace, plain sums' too, take 2 to 3 ms more, often every other one (`1798042740`).
pub fn fastest_replay_us<T: tt_device::Transport>(
    s: &mut Session<T>,
    copies: usize,
    call: &mut dyn FnMut(&mut Session<T>) -> DramTensor,
) -> f64 {
    s.begin_trace().expect("a capture starts");
    let outs: Vec<_> = (0..copies).map(|_| call(s)).collect();
    let id = s.end_trace().expect("the capture is a trace");
    let us: Vec<f64> = (0..12)
        .map(|_| {
            let start = std::time::Instant::now();
            s.replay(id).expect("the trace replays");
            s.sync().expect("the card finishes its queue");
            start.elapsed().as_secs_f64() * 1e6
        })
        .skip(3)
        .collect();
    s.release_trace(id).expect("the trace is alive");
    for t in outs {
        s.free(t).expect("the tensor is alive");
    }
    us.into_iter().fold(f64::INFINITY, f64::min)
}
