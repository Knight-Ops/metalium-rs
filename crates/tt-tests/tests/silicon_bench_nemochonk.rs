//! Decode tok/s of the real NemoChonk checkpoint on one card through the expert pager
//! (`nemochonk::pager::ExpertRing`) — the hill-climb measurement against rapidtt's
//! 132-138 tok/s (7.2-7.6 ms/token) over long generations on this checkpoint; its
//! README publishes 147 tok/s one user on one card. Not in `SMOKE`: it needs the
//! local 63 GB checkpoint, named by `NEMOCHONK_CHECKPOINT`.
//!
//! ```bash
//! NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
//!   cargo xtask bench --release --device 0 --include-ignored \
//!   --filter silicon_bench_nemochonk --timeout-secs 3600
//! ```
//!
//! Knobs: `NEMOCHONK_EXPERT_RING` (ring slots per layer, default 16), `NEMOCHONK_DECODE_TOKENS`
//! (default 32; a long run of 512-1024 matches rapidtt's measurement), `NEMOCHONK_PROMPT`
//! (comma-separated token ids, default `3,17,42,9`), `NEMOCHONK_HOST_EXPERTS=1` (pin all 28
//! MoE layers' experts in 47.25 GiB of read-only host memory and gather them on the card;
//! launch with room for it, e.g. `numactl --interleave=0,2,3`), `NEMOCHONK_TRACED=1` with
//! `NEMOCHONK_WHOLE_TRACE=1` (whole-step `TracedNemo` instead of `SegmentedNemo`), and
//! `NEMOCHONK_STEP_TRACE` for the per-step bench diagnostics (off the timed path; off by
//! default). Decode throughput is the sum of the decode steps' wall times (token choice
//! included), excluding prefill and benchmark diagnostics. `TT_TILES=all` uses the whole card
//! (the default is the one gate tile). Never run two silicon jobs on one card at once; after a
//! card reset event an ASIC reset may be needed before compute tests are trustworthy
//! (`docs/learnings/silicon-operating-notes.md`). Every number printed states the
//! performance contract (ADR 0008), not bit-exactness.

#![cfg(feature = "silicon")]

use std::path::Path;
use std::time::Instant;

use burn_tt::{TtBackend, TtDevice};
use tt_device::HostMemory;
use tt_models::nemochonk::model::NemoModel;
use tt_tests::burn_device::{with_device, Config};

#[test]
#[ignore = "a benchmark: NEMOCHONK_CHECKPOINT=... cargo xtask bench --release --device 0 --include-ignored --filter silicon_bench_nemochonk"]
fn nemochonk_decode_through_the_expert_pager() {
    let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
        return;
    };
    let dir = Path::new(&dir);
    let prompt: Vec<u32> = std::env::var("NEMOCHONK_PROMPT")
        .ok()
        .map(|v| v.split(',').map(|t| t.trim().parse().unwrap()).collect())
        .unwrap_or_else(|| vec![3, 17, 42, 9]);
    let n_decode: usize = std::env::var("NEMOCHONK_DECODE_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let ring = std::env::var("NEMOCHONK_EXPERT_RING")
        .ok()
        .unwrap_or_else(|| "16".into());

    // Plain `TtBackend` by default; `NEMOCHONK_FUSION=1` runs the fusion stream
    // (`burn_tt::Tt`). Ops fall back individually and the wall is unchanged; see
    // `failed-approaches.md` ("Dispatch").
    let fusion = std::env::var("NEMOCHONK_FUSION").as_deref() == Ok("1");
    with_device(Config::default(), |d: TtDevice| {
        if fusion {
            run::<burn_tt::Tt>(dir, &d, &prompt, n_decode, &ring, "fusion");
        } else if std::env::var("NEMOCHONK_TRACED").is_ok() {
            let mut m = NemoModel::<TtBackend>::load(dir, &d).unwrap();
            m.pack_bf16();
            if std::env::var("NEMOCHONK_WHOLE_TRACE").is_ok() {
                run_whole_traced(m, &d, &prompt, n_decode, &ring, "whole-traced");
            } else {
                run_traced(m, &d, &prompt, n_decode, &ring, "traced");
            }
        } else {
            run::<TtBackend>(dir, &d, &prompt, n_decode, &ring, "eager");
        }
    })
}

/// `NEMOCHONK_HOST_EXPERTS=1`: pin every MoE layer's `gate` and `down` experts in read-only
/// host memory (47.25 GiB for the real checkpoint) so the card gathers them by routing id
/// (ADR 0011). Launch with a memory policy that has room for it (e.g.
/// `numactl --interleave=0,2,3`).
fn stage_host_experts<B: burn::tensor::backend::Backend>(m: &mut NemoModel<B>) {
    if std::env::var("NEMOCHONK_HOST_EXPERTS").as_deref() != Ok("1") {
        return;
    }
    let kmd = tt_kmd::Kmd::open(tt_tests::backend::device_index()).unwrap();
    let t0 = Instant::now();
    let pinned = std::cell::Cell::new(0usize);
    let count = std::cell::Cell::new(0usize);
    let mut pin = |bytes: usize, fill: &mut dyn FnMut(&mut [u8])| {
        let buf = kmd
            .pin_host_read_only(bytes, fill)
            .unwrap_or_else(|e| panic!("pin {bytes} bytes of host experts: {e}"));
        pinned.set(pinned.get() + buf.len());
        count.set(count.get() + 1);
        if count.get() % 8 == 0 {
            eprintln!(
                "host experts: {} segments pinned ({:.1} GiB) after {:.1}s",
                count.get(),
                pinned.get() as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
        Box::new(buf) as Box<dyn tt_device::HostMemory>
    };
    let layers = m
        .stage_host_experts(&mut pin)
        .unwrap_or_else(|e| panic!("stage host experts: {e}"));
    eprintln!(
        "host experts: {} layers, {:.2} GiB pinned and packed in {:.1}s",
        layers,
        pinned.get() as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64()
    );
}

fn run<B>(dir: &Path, d: &TtDevice, prompt: &[u32], n_decode: usize, ring: &str, mode: &str)
where
    B: burn::tensor::backend::Backend<Device = TtDevice> + burn_tt::storage::StorageBackend,
{
    let mut m = NemoModel::<B>::load(dir, d).unwrap();
    m.pack_bf16();
    stage_host_experts(&mut m);
    // `NEMOCHONK_KV_NVME=<dir>` pages the KV/indexer history to NVMe under `<dir>`
    // (`nemochonk::kv_page`), for contexts beyond the GDDR window; the default state
    // is the fixed-capacity GDDR one.
    let mut st = match std::env::var("NEMOCHONK_KV_NVME") {
        Ok(kv_dir) => {
            let dir = std::path::PathBuf::from(kv_dir);
            eprintln!("kv: paged to NVMe under {}", dir.display());
            m.new_state_paged(d, &dir)
        }
        Err(_) => m.new_state(d),
    };

    let t0 = Instant::now();
    let mut pending = 0u32;
    for &t in prompt {
        pending = NemoModel::<B>::greedy(&m.step(&mut st, t));
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "prefill[{mode}]: {} tokens in {prefill_s:.2}s = {:.1} tok/s (performance contract, ADR 0008)",
        prompt.len(),
        prompt.len() as f64 / prefill_s
    );

    let trace = std::env::var("NEMOCHONK_STEP_TRACE").is_ok();
    // Process-wide CPU ticks (utime+stime from /proc/self/stat), to tell a host-bound
    // step (CPU ~= wall) from one waiting on the server channel/device (CPU << wall).
    let ticks = || -> u64 {
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
        let after = stat.rsplit(')').next().unwrap();
        let f: Vec<&str> = after.split_whitespace().collect();
        // f[0] is the state; utime/stime are fields 14/15 = f[11]/f[12].
        f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap()
    };
    // Per-thread CPU by thread name, to name the thread the wall waits on.
    let per_thread = || -> Vec<(String, u64, u64)> {
        let mut out: Vec<(String, u64, u64)> = Vec::new();
        for e in std::fs::read_dir("/proc/self/task").unwrap().flatten() {
            let tid = e.file_name().to_string_lossy().to_string();
            let Ok(stat) = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")) else {
                continue;
            };
            let after = stat.rsplit(')').next().unwrap();
            let f: Vec<&str> = after.split_whitespace().collect();
            // f[11]/f[12] are utime/stime (fields 14/15).
            let cpu = f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap();
            let stime = f[12].parse::<u64>().unwrap();
            let comm = std::fs::read_to_string(format!("/proc/self/task/{tid}/comm"))
                .unwrap_or_default()
                .trim()
                .to_string();
            match out.iter_mut().find(|(c, _, _)| *c == comm) {
                Some(e) => {
                    e.1 += cpu;
                    e.2 += stime;
                }
                None => out.push((comm, cpu, stime)),
            }
        }
        out.sort_by_key(|(_, c, _)| std::cmp::Reverse(*c));
        out
    };
    let mut toks = Vec::with_capacity(n_decode);
    let mut decode_s = 0.0;
    for i in 0..n_decode {
        let diag = trace.then(|| (ticks(), per_thread()));
        toks.push(pending);
        let ts = Instant::now();
        pending = NemoModel::<B>::greedy(&m.step(&mut st, pending));
        let step_s = ts.elapsed().as_secs_f64();
        decode_s += step_s;
        if let Some((c0, t0)) = diag {
            let cpu_ms = (ticks() - c0) * 1000 / 100; // USER_HZ = 100
            let t1 = per_thread();
            eprintln!(
                "decode step {i} [{mode}]: {step_s:.2}s wall, {:.2}s cpu all-threads; per-thread ms: {}",
                cpu_ms as f64 / 1000.0,
                t1.iter()
                    .map(|(c, t, st)| {
                        let (t0v, s0v) = t0
                            .iter()
                            .find(|(c2, _, _)| c2 == c)
                            .map(|(_, x, y)| (*x, *y))
                            .unwrap_or((0, 0));
                        let d = t.saturating_sub(t0v);
                        let ds = st.saturating_sub(s0v);
                        format!("{c}={:.1}s({:.1} sys)", d as f64 / 100.0, ds as f64 / 100.0)
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
    eprintln!(
        "decode[{mode}]: {n_decode} tokens in {decode_s:.2}s = {:.1} tok/s (performance contract, ADR 0008; ring={ring} slots)",
        n_decode as f64 / decode_s
    );
    eprintln!("greedy tokens: {toks:?}");
    // Server-thread time by the op that queued each job (frees included), so the
    // host-bound wall can be split into op bodies vs free/queue jobs.
    if std::env::var("NEMOCHONK_SERVER_REPORT").is_ok() {
        for s in burn_tt::server_report().iter().take(15) {
            eprintln!(
                "server: {:8.1} ms in {:6} jobs  {}",
                s.time.as_secs_f64() * 1000.0,
                s.jobs,
                s.op
            );
        }
    }
}

/// The whole-step traced decode bench (`NEMOCHONK_TRACED=1 NEMOCHONK_WHOLE_TRACE=1`):
/// one trace of the complete step over the maximum capacity (`TracedNemo`), with position
/// and prefix mask as trace inputs, replayed per token with one trace run.
fn run_whole_traced(
    mut m: NemoModel<TtBackend>,
    d: &TtDevice,
    prompt: &[u32],
    n_decode: usize,
    ring: &str,
    mode: &str,
) {
    use burn::tensor::{Int, Tensor, TensorData};
    use tt_models::nemochonk::traced::TracedNemo;
    stage_host_experts(&mut m);
    let total = prompt.len() + n_decode;
    eprintln!("gddr after load: {:?}", burn_tt::gddr_free_probe(*d));
    let mut tn = TracedNemo::new(m, total + 1, d).unwrap();
    burn_tt::set_capture_reuse(*d, true).unwrap();
    let t0 = Instant::now();
    let tok = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(vec![0i64], [1, 1]), d);
    tn.capture(&tok).unwrap();
    eprintln!("gddr after capture: {:?}", burn_tt::gddr_free_probe(*d));
    eprintln!(
        "capture[{mode}]: {} positions in one trace, {:.1}s (ring={ring})",
        total + 1,
        t0.elapsed().as_secs_f64()
    );
    tn.reset().unwrap();
    let greedy = |l: &[f32]| -> u32 {
        l.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };
    let t0 = Instant::now();
    let mut pending = 0u32;
    for (i, &t) in prompt.iter().enumerate() {
        let logits = tn.step(t, i + 1).unwrap();
        pending = greedy(&logits);
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "prefill[{mode}]: {} tokens in {prefill_s:.2}s = {:.1} tok/s (performance contract, ADR 0008)",
        prompt.len(),
        prompt.len() as f64 / prefill_s
    );
    let trace = std::env::var("NEMOCHONK_STEP_TRACE").is_ok();
    let mut toks = Vec::with_capacity(n_decode);
    let mut decode_s = 0.0;
    for i in 0..n_decode {
        toks.push(pending);
        let ts = Instant::now();
        let logits = tn.step(pending, prompt.len() + i + 1).unwrap();
        pending = greedy(&logits);
        let step_s = ts.elapsed().as_secs_f64();
        decode_s += step_s;
        if trace {
            eprintln!("decode step {i} [{mode}]: {step_s:.2}s");
        }
    }
    eprintln!(
        "decode[{mode}]: {n_decode} tokens in {decode_s:.2}s = {:.1} tok/s (performance contract, ADR 0008; ring={ring} slots)",
        n_decode as f64 / decode_s
    );
    eprintln!("greedy tokens: {toks:?}");
}

/// The segment-wise traced decode bench (`NEMOCHONK_TRACED=1`): every MoE block's ring
/// is paged, each segment of the step captured once per length into one shared-state trace
/// set, and each token replays the segments with the pager's id read-back between them.
fn run_traced(
    mut m: NemoModel<TtBackend>,
    d: &TtDevice,
    prompt: &[u32],
    n_decode: usize,
    ring: &str,
    mode: &str,
) {
    use tt_models::nemochonk::traced::SegmentedNemo;
    stage_host_experts(&mut m);
    for b in &mut m.blocks {
        if let Some(tt_models::nemochonk::model::Ffn::Moe(w)) = &mut b.ffn {
            w.page_through_ring();
        }
    }
    let total = prompt.len() + n_decode;
    eprintln!("gddr after load: {:?}", burn_tt::gddr_free_probe(*d));
    let mut sn = SegmentedNemo::new(m, total + 1, d).unwrap();
    eprintln!(
        "gddr after SegmentedNemo::new: {:?}",
        burn_tt::gddr_free_probe(*d)
    );
    burn_tt::set_capture_reuse(*d, true).unwrap();
    let t0 = Instant::now();
    for len in 1..=total {
        sn.capture(len, 0).unwrap();
        eprintln!(
            "gddr after capture len {len}: {:?}",
            burn_tt::gddr_free_probe(*d)
        );
    }
    eprintln!(
        "capture[{mode}]: {} lengths in {:.1}s (ring={ring})",
        total,
        t0.elapsed().as_secs_f64()
    );
    sn.reset().unwrap();
    // Prefill: replay steps for the prompt.
    let t0 = Instant::now();
    let mut pending = 0u32;
    for (i, &t) in prompt.iter().enumerate() {
        let logits = sn.step(t, i + 1).unwrap();
        pending = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "prefill[{mode}]: {} tokens in {prefill_s:.2}s = {:.1} tok/s (performance contract, ADR 0008)",
        prompt.len(),
        prompt.len() as f64 / prefill_s
    );
    let trace = std::env::var("NEMOCHONK_STEP_TRACE").is_ok();
    let mut toks = Vec::with_capacity(n_decode);
    let mut decode_s = 0.0;
    for i in 0..n_decode {
        toks.push(pending);
        let ts = Instant::now();
        let logits = sn.step(pending, prompt.len() + i + 1).unwrap();
        pending = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32;
        let step_s = ts.elapsed().as_secs_f64();
        decode_s += step_s;
        if trace {
            eprintln!("decode step {i} [{mode}]: {step_s:.2}s");
        }
    }
    eprintln!(
        "decode[{mode}]: {n_decode} tokens in {decode_s:.2}s = {:.1} tok/s (performance contract, ADR 0008; ring={ring} slots)",
        n_decode as f64 / decode_s
    );
    eprintln!("greedy tokens: {toks:?}");
}
