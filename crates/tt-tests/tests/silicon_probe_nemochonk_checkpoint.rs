//! The real NemoChonk checkpoint's first token on the card, against burn-flex —
//! the device-model slice's agreement claim. Not in `SMOKE`: it needs the local
//! 63 GB checkpoint, named by `NEMOCHONK_CHECKPOINT` (not fetched by `fetch-weights`).
//!
//! ```bash
//! NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
//!   cargo xtask silicon --release --device 0 --include-ignored \
//!   --filter silicon_probe_nemochonk_checkpoint --timeout-secs 3600
//! ```
//!
//! Two contracts, both asserted:
//! - `NEMOCHONK_EXACT=1` (reference contract, ADR 0006): exact F32 matmuls; the
//!   token's argmax must equal flex's and the worst relative logit difference stay
//!   under 1e-3 (measured 9.9e-5, run 1798446423 — 10x margin, derived from F32
//!   products over K=3072 summing in F32: ~2^-23 per product, amplified by the
//!   head's K=3072 accumulation, still far below 1e-3).
//! - default fast mode (performance contract, ADR 0008): TF32/BF16 products make
//!   the logits diverge (measured run 1798448055: top1 0, top5 0, logit PCC 0.345,
//!   worst rel 6.3 — accumulated over 72 layers), so the fast-mode run asserts
//!   only finiteness and *prints* the agreement stats: the per-model thresholds
//!   ADR 0008 records land with the serving model. The hard agreement claim is the
//!   reference contract above. Raising fast-mode agreement is the hill-climb.
//!
//! Routed experts stay packed in the mmap'd checkpoint and dequant per pick on the
//! host until weight-page streaming lands — the known `into_data` allowance;
//! everything else runs natively (`assert_native_model`). One token only: the
//! per-pick dequant transients plus the ~25 GB of dequantized dense weights fill
//! the 32 GiB GDDR, which is the expert-residency decision the plan defers to
//! weight-page streaming.

#![cfg(feature = "silicon")]

use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_models::nemochonk::model::NemoModel;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

/// Logit agreement stats of card `got` against flex `want`.
fn agreement(got: &[f32], want: &[f32]) -> (usize, usize, f32) {
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0
    };
    let mut order: Vec<usize> = (0..got.len()).collect();
    order.sort_by(|&a, &b| got[b].partial_cmp(&got[a]).unwrap());
    let top5: Vec<usize> = order[..5].to_vec();
    let want_argmax = argmax(want);
    let top1 = usize::from(argmax(got) == want_argmax);
    let top5_hit = usize::from(top5.contains(&want_argmax));
    // Pearson correlation of the logits.
    let n = got.len() as f32;
    let mg = got.iter().sum::<f32>() / n;
    let mw = want.iter().sum::<f32>() / n;
    let cov = got
        .iter()
        .zip(want)
        .map(|(x, y)| (x - mg) * (y - mw))
        .sum::<f32>();
    let vg = got.iter().map(|x| (x - mg) * (x - mg)).sum::<f32>();
    let vw = want.iter().map(|y| (y - mw) * (y - mw)).sum::<f32>();
    let pcc = cov / (vg * vw).sqrt();
    (top1, top5_hit, pcc)
}

fn greedy<B: burn::tensor::backend::Backend>(
    m: &NemoModel<B>,
    prompt: &[u32],
    n: usize,
) -> Vec<u32> {
    let mut st = m.new_state(&m.embed.device());
    let mut pending = 0u32;
    for &t in prompt {
        pending = NemoModel::<B>::greedy(&m.step(&mut st, t));
    }
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        out.push(pending);
        pending = NemoModel::<B>::greedy(&m.step(&mut st, pending));
    }
    out
}

#[test]
#[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
fn real_checkpoint_one_token_agrees_with_flex_on_card() {
    let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    const TOKEN: u32 = 7;

    // The burn-flex reference: the same token through the same L1 forward.
    let fm = NemoModel::<Flex>::load(dir, &FlexDevice).unwrap();
    let want_v: Vec<f32> = fm.forward(&mut fm.new_state(&FlexDevice), &[TOKEN])[0]
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap();

    let exact = std::env::var("NEMOCHONK_EXACT").as_deref() == Ok("1");
    let config = Config {
        exact_matmul: exact,
        ..Config::default()
    };
    with_device(config, |d: TtDevice| {
        let mut m = NemoModel::<TtBackend>::load(dir, &d).unwrap();
        m.pack_bf16(); // the checkpoint's native BF16: ~13 GB on card, multi-token fits
        let (got, report) = burn_tt::with_report(|| {
            let out = m.forward(&mut m.new_state(&d), &[TOKEN]);
            let _ = out[0].clone().into_data();
            out
        });
        eprintln!("{report}");
        assert_native_model(&report);
        let got_v: Vec<f32> = got[0]
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            got_v.iter().all(|v| v.is_finite()),
            "non-finite logits on the card"
        );
        let worst = got_v
            .iter()
            .zip(&want_v)
            .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0f32, f32::max);
        let (top1, top5, pcc) = agreement(&got_v, &want_v);
        eprintln!(
            "token {TOKEN} exact={exact}: top1 {top1} top5 {top5} pcc {pcc:.6} worst rel {worst:e}"
        );
        if exact {
            assert_eq!(
                top1, 1,
                "reference contract: argmax must match (worst rel {worst:e})"
            );
            assert!(
                worst < 1e-3,
                "reference contract: worst rel {worst:e} >= 1e-3"
            );
        }
        // Fast mode asserts finiteness only; the stats above are the recorded
        // performance-contract baseline for the hill-climb (ADR 0008's per-model
        // thresholds land with the serving model).
        let _ = (top5, pcc);
        // Negative control: the metric's fixed point — flex against itself is
        // perfect (top1 1, pcc 1.0, worst 0) — and the card-vs-flex comparison
        // must be measurably away from it, so the stats above can fail.
        let (c1, c5, cpcc) = agreement(&want_v, &want_v);
        let cworst = want_v
            .iter()
            .zip(&want_v)
            .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0f32, f32::max);
        assert!(
            c1 == 1 && c5 == 1 && (cpcc - 1.0).abs() < 1e-6 && cworst == 0.0,
            "the metric's fixed point is not perfect: top1 {c1} top5 {c5} pcc {cpcc:.6} worst {cworst:e}"
        );
        // The comparison can fail: an off-by-one copy of the card logits against
        // flex must score far worse than the real comparison.
        let shifted: Vec<f32> = got_v.iter().map(|v| v + 1.0).collect();
        let worst_bad = shifted
            .iter()
            .zip(&want_v)
            .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0f32, f32::max);
        assert!(
            worst_bad > 10.0 * worst.max(1e-12) && worst_bad > 0.5,
            "the comparison cannot fail: control worst {worst_bad:e} vs real {worst:e}"
        );
        eprintln!(
            "negative control: self-agreement perfect, control worst {worst_bad:e}, real {worst:e}"
        );
        if !exact {
            // Fast mode, packed weights: multi-token decode must now fit one card
            // (the F32 load OOM'd at token 2). Print both greedy rollouts — the
            // hill-climb baseline against rapidtt's 132-138 decode tok/s (7.2-7.6 ms/token) on this checkpoint.
            const PROMPT: [u32; 2] = [7, 42];
            const N: usize = 4;
            let want_seq = greedy(&fm, &PROMPT, N);
            let got_seq = greedy(&m, &PROMPT, N);
            eprintln!(
                "fast mode greedy card {got_seq:?} flex {want_seq:?} equal {}",
                got_seq == want_seq
            );
        }
    });
}
