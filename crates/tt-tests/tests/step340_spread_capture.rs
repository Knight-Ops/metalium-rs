//! `docs/guide/traced-execution.md`: a capture whose own programs fill unit 0's program cache is
//! refused typed ([`TraceError::ProgramsCrowded`]), and taken again with
//! `Session::set_spread_capture` on it fits: the ops between two products are dealt from a start
//! unit hashed from the product before them, not unit 0, so their programs land on other units.
//! Unit 0 runs a part of every op dealt from it, so dealt from unit 0 it holds every distinct
//! program a trace has (Qwen4's traced selection past 2,051 tokens was refused there).
//!
//! Three products on eight units, two runs of three distinct element-wise ops on two units
//! between them. The claims:
//! - **Spread moves programs off unit 0.** With the full cache, the trace dealt spread holds fewer
//!   program bytes on unit 0 than dealt from unit 0.
//! - **Refused typed, then fits.** With unit 0's cache cut to between the two, the capture dealt
//!   from unit 0 is refused as crowded (the control) with program segments off
//!   (`Session::set_program_segments(false)`), and dealt spread it is kept.
//! - **Or kept segmented.** With program segments on (the default), the same capture dealt from
//!   unit 0 is kept: unit 0's stream copies back the programs its later segments run
//!   (`step354_program_segments`), its run and replays the ops run fresh, bit for bit.
//! - **Same bits.** Both kept traces, their capture's own run and replays over new inputs, are the
//!   ops run fresh, bit for bit.

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, Spread, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise, TensorError};
use tt_kernels::trace::TraceError;
use tt_ttsim::fork_scope;

const K: usize = 1024;
/// The element-wise ops' operand: `[1, 64]`, two tiles, so two units each.
const Z: usize = 64;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn assert_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: element {i}: {g} vs {w}");
    }
}

fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// The product, then three element-wise ops on `z`, twice, then the last product: `(y, f)`.
fn forward<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    z: &DramTensor,
) -> Result<(DramTensor, DramTensor), TensorError> {
    let mm = |s: &mut Session<T>, a: &DramTensor, b: &DramTensor| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
    };
    let ew = |s: &mut Session<T>, kind, scalar, a: &DramTensor, b: Option<&DramTensor>| {
        s.eltwise(
            Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            },
            a,
            b,
        )
    };
    let h = mm(s, x, &w[0])?;
    let a = ew(s, kind::MUL_SCALAR, 0.5, z, None)?;
    let b = ew(s, kind::RELU, 0.0, &a, None)?;
    let c = ew(s, kind::ADD, 0.0, &b, Some(z))?;
    let g = mm(s, &h, &w[1])?;
    let d = ew(s, kind::ADD_SCALAR, 0.25, &c, None)?;
    let e = ew(s, kind::SUB, 0.0, &d, Some(z))?;
    let f = ew(s, kind::MUL, 0.0, &e, Some(z))?;
    let y = mm(s, &g, &w[2])?;
    for t in [h, a, b, c, g, d, e] {
        s.free(t)?;
    }
    Ok((y, f))
}

/// The ops run fresh on input `seed`: `y` and `f`, downloaded.
fn fresh<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    z: &DramTensor,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    s.write(x, &values(seed, K)).unwrap();
    s.write(z, &values(seed + 1000, Z)).unwrap();
    let (y, f) = forward(s, w, x, z).unwrap();
    let got = (s.download(&y).unwrap(), s.download(&f).unwrap());
    s.free(y).unwrap();
    s.free(f).unwrap();
    got
}

/// Capture [`forward`] dealt spread or from unit 0: the trace and unit 0's program bytes held,
/// its capture's own run and its replays over `inputs` checked against the ops run fresh; or the
/// capture's refusal.
fn captured<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 3],
    x: &DramTensor,
    z: &DramTensor,
    spread: bool,
    inputs: &[u64],
) -> Result<u64, TensorError> {
    s.write(x, &values(inputs[0], K)).unwrap();
    s.write(z, &values(inputs[0] + 1000, Z)).unwrap();
    s.set_spread_capture(spread);
    s.begin_trace().unwrap();
    let out = forward(s, w, x, z);
    let id = s.end_trace();
    s.set_spread_capture(false);
    let id = id?;
    let (y, f) = out.expect("a kept capture's ops all queued");
    let held = s.program_room(0).held;
    let mut runs = vec![(s.download(&y).unwrap(), s.download(&f).unwrap())];
    for &seed in &inputs[1..] {
        s.write(x, &values(seed, K)).unwrap();
        s.write(z, &values(seed + 1000, Z)).unwrap();
        s.replay(id).unwrap();
        s.sync().unwrap();
        runs.push((s.download(&y).unwrap(), s.download(&f).unwrap()));
    }
    s.release_trace(id).unwrap();
    s.free(y).unwrap();
    s.free(f).unwrap();
    for (i, (&seed, (y, f))) in inputs.iter().zip(&runs).enumerate() {
        let (want_y, want_f) = fresh(s, w, x, z, seed);
        assert_bits(&format!("spread {spread}, run {i}, y"), y, &want_y);
        assert_bits(&format!("spread {spread}, run {i}, f"), f, &want_f);
    }
    Ok(held)
}

#[test]
fn a_capture_crowding_unit_0_is_refused_typed_and_fits_spread_bit_for_bit() {
    with_session(|s| {
        s.set_spread(Spread::Fixed(8));
        let w = [(1, K), (2, K), (3, 256)]
            .map(|(seed, n)| s.upload(&values(seed, K * n), K, n).unwrap());
        let x = s.upload(&values(10, K), 1, K).unwrap();
        let z = s.upload(&values(11, Z), 1, Z).unwrap();
        let _ = fresh(s, &w, &x, &z, 10);
        let inputs = [10, 20, 21];
        let from_0 = captured(s, &w, &x, &z, false, &inputs).unwrap();
        let spread = captured(s, &w, &x, &z, true, &inputs).unwrap();
        println!("unit 0 holds {from_0} program bytes dealt from it, {spread} dealt spread");
        assert!(
            spread < from_0,
            "dealt spread, unit 0 holds fewer of the trace's program bytes"
        );
        // Unit 0's cache cut to between the two: dealt from unit 0 the capture is refused, as
        // crowded, and spread it is kept.
        let limit = (spread + from_0) / 2;
        s.limit_unit_program_cache(0, limit).unwrap();
        s.set_program_segments(false);
        match captured(s, &w, &x, &z, false, &inputs) {
            Err(TensorError::Trace(TraceError::ProgramsCrowded(why))) => {
                println!("dealt from unit 0 in {limit} bytes: refused, {why}")
            }
            other => panic!("dealt from unit 0 in {limit} bytes, expected crowded: {other:?}"),
        }
        s.set_program_segments(true);
        let segmented = captured(s, &w, &x, &z, false, &inputs).unwrap();
        println!(
            "dealt from unit 0 in {limit} bytes with program segments: kept, holds {segmented}"
        );
        let kept = captured(s, &w, &x, &z, true, &inputs).unwrap();
        println!("dealt spread in {limit} bytes: kept, unit 0 holds {kept}");
        assert!(kept <= limit, "unit 0 holds what fits its cut cache");
        s.limit_program_cache(u64::MAX).unwrap();
        for t in w.into_iter().chain([x, z]) {
            s.free(t).unwrap();
        }
    });
}
