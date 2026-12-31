//! What the language-model gates share: a pretrained model on the device against the same model on
//! burn-flex, and a traced generation against the eager one (`step167`, `step187`, `step188`).
//! Each gate includes it with `mod ladder_support;` and uses what it needs.
#![allow(dead_code)]

use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_models::generate::{
    generate_fixed, EagerDecoder, FixedShapeDecoder, Generation, Shapes, TracedGenerator,
};
use tt_models::llama::{Llama, LlamaConfig, Precision};
use tt_tests::burn_device::{assert_native_model, with_device, Config};
use tt_tests::compare::bits;
use tt_tests::data::argmax;

/// The top-1 logit's margin over the second.
pub fn gap(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| b.total_cmp(a));
    s[0] - s[1]
}

/// The device's predictions against the host's on the same inputs: finite, and the top-1 equal at
/// every position but a rounding tie. The largest difference and the closest margin are printed, not
/// bounded: two backends that round differently agree on the answer, which is the claim.
///
/// **A rounding tie**, measured, not a tolerance: a position whose top-1 differs is one where the
/// host's own margin (top-1 over the second) is under the largest `|host - device|` the two already
/// showed at the positions before it, where they agreed. Their rounding moves a logit that far, so
/// either answer is theirs; a first position, or a margin above that, still fails. After a tie the
/// device's chosen token is another (a free-running generation): the inputs part, and what follows is
/// not compared. Teacher-forced, the inputs stay the host's, and every position is compared. (An
/// unseeded toy drew such ties by chance: step278, `1796936370`, margin 0.0002 against 1.6e-2
/// measured; `1796942303`, 0.0179 against 3.1e-2.)
pub fn compare(label: &str, host: &Generation, device: &Generation) {
    let mut worst = 0f32;
    let mut scale = 0f32;
    for (h, d) in host.logits.iter().zip(&device.logits) {
        for (a, b) in h.iter().zip(d) {
            worst = worst.max((a - b).abs());
            scale = scale.max(a.abs());
        }
    }
    eprintln!(
        "{label}: max |flex - device| {worst:.4e} against a largest logit of {scale:.4}; \
         top-1 margin of the closest position {:.4}",
        host.logits.iter().map(|l| gap(l)).fold(f32::MAX, f32::min)
    );
    assert!(
        device.logits.iter().flatten().all(|v| v.is_finite()),
        "a non-finite logit"
    );
    // The largest difference at the positions compared so far, all agreeing.
    let mut seen = 0f32;
    for (i, (h, d)) in host.logits.iter().zip(&device.logits).enumerate() {
        let here = h
            .iter()
            .zip(d)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        if argmax(d) != argmax(h) {
            assert!(
                gap(h) < seen,
                "{label}: the top-1 prediction at position {i} differs (flex {}, device {}; flex \
                 margin {:.4}, at or above the {seen:.4e} the backends differed by before it)",
                argmax(h),
                argmax(d),
                gap(h)
            );
            eprintln!(
                "{label}: a rounding tie at position {i} (flex {}, device {}): flex margin {:.4} \
                 under the {seen:.4e} measured before it",
                argmax(h),
                argmax(d),
                gap(h)
            );
            let parted = device.tokens.get(i) != host.tokens.get(i);
            if parted {
                eprintln!("{label}: the generations part there; the rest is not compared");
                return;
            }
        }
        seen = seen.max(here);
    }
}

/// A pretrained model on the device against the same one on burn-flex: `steps` greedy tokens after
/// `prompt` on the host, then on the device both free-running and teacher-forced with the host's
/// tokens, under `assert_native_model`. The host model is dropped before the device one loads, so a
/// large model is in memory once at a time. The claim is the teacher-forced top-1 at every
/// position; where free-running decoding parts is printed.
pub fn flex_then_device<H: EagerDecoder<Flex>, T: EagerDecoder<TtBackend>>(
    config: Config,
    precision: Precision,
    prompt: &[i32],
    steps: usize,
    load_flex: impl FnOnce() -> H,
    load_tt: impl FnOnce(&TtDevice) -> T,
) {
    let (free_host, forced_host) = {
        let host_model = load_flex();
        let free = host_model.generate(prompt, steps, precision, &FlexDevice);
        let forced = host_model.forced(prompt, &free.tokens, precision, &FlexDevice);
        (free, forced)
    };

    with_device(config, |d| {
        let model = load_tt(&d);
        let ((free, forced), report) = burn_tt::with_report(|| {
            (
                model.generate(prompt, steps, precision, &d),
                model.forced(prompt, &free_host.tokens, precision, &d),
            )
        });
        eprintln!("{report}");
        for (label, g) in [("free-running", &free), ("teacher-forced", &forced)] {
            eprintln!(
                "{label}: prompt {:.2?}, then per token {:?}",
                g.times[0],
                g.times[1..]
                    .iter()
                    .map(|t| format!("{t:.0?}"))
                    .collect::<Vec<_>>()
            );
        }
        assert_native_model(&report);

        compare("teacher-forced", &forced_host, &forced);
        match free
            .tokens
            .iter()
            .zip(&free_host.tokens)
            .position(|(a, b)| a != b)
        {
            None => eprintln!(
                "free-running: {} tokens, identical: {:?}",
                free.tokens.len(),
                free.tokens
            ),
            Some(i) => eprintln!(
                "free-running: first divergence at token {i}: flex {:?}, device {:?}",
                free_host.tokens, free.tokens
            ),
        }
    });
}

/// A prompt of `len` ids below `vocab`, not all alike.
pub fn prompt(len: usize, vocab: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((7 + 31 * i * i + 13 * i) % vocab) as i32)
        .collect()
}

pub fn assert_same(got: &Generation, want: &Generation, what: &str) {
    assert_eq!(got.tokens, want.tokens, "{what}: tokens");
    assert_eq!(got.logits.len(), want.logits.len(), "{what}: predictions");
    for (i, (g, w)) in got.logits.iter().zip(&want.logits).enumerate() {
        assert_eq!(bits(g), bits(w), "{what}: logits {i}");
    }
}

/// Build a generator, checking that its captures and warm-up ran natively: the trace inputs it
/// makes resident are the only transfers outside an op (uploads, nothing read back or staged).
pub fn traced<'m, M: FixedShapeDecoder<TtBackend>>(
    model: &'m M,
    shapes: &Shapes,
    d: &TtDevice,
) -> TracedGenerator<'m, M, TtBackend> {
    let (g, report) = burn_tt::with_report(|| TracedGenerator::new(model, shapes, d));
    let report = burn_tt::Report(
        report
            .0
            .into_iter()
            .filter(|s| !(s.op == "(outside an op)" && s.downloaded == 0 && s.staged == 0))
            .collect(),
    );
    assert_native_model(&report);
    g.unwrap()
}

/// A traced generation, checking that the host built no Burn op for it: what runs is replays,
/// their inputs written and their logits read.
pub fn generate(
    g: &TracedGenerator<'_, impl FixedShapeDecoder<TtBackend>, TtBackend>,
    p: &[i32],
    steps: usize,
) -> Generation {
    let (out, report) = burn_tt::with_report(|| g.generate(p, steps));
    for s in &report.0 {
        assert_eq!(s.op, "(outside an op)", "a traced generation ran a Burn op");
        assert_eq!(s.staged, 0, "a traced generation staged");
    }
    out.unwrap()
}

/// A Llama `model`'s traced generation (`shapes`) of each prompt length in `lengths`, `steps`
/// tokens, bit for bit against the eager fixed-shape schedule and the growing cache.
pub fn traced_equals_eager(
    model: &Llama<TtBackend>,
    shapes: &Shapes,
    lengths: &[usize],
    steps: usize,
    what: &str,
    d: &TtDevice,
) {
    let vocab = model.config().vocab;
    let g = traced(model, shapes, d);
    for &len in lengths {
        let p = prompt(len, vocab);
        let got = generate(&g, &p, steps);
        let fixed = generate_fixed(model, &p, steps, shapes, d).unwrap();
        assert_same(
            &got,
            &fixed,
            &format!("{what}, prompt {len}, eager fixed schedule"),
        );
        let growing = model.generate(&p, steps, Precision::F32, d);
        assert_same(
            &got,
            &growing,
            &format!("{what}, prompt {len}, growing cache"),
        );
    }
}

/// Shapes SmolLM2 does not have, each two layers, each with its own of `rope_thetas`.
pub fn synthetic_configs(rope_thetas: [f64; 3]) -> Vec<(&'static str, LlamaConfig)> {
    let base = LlamaConfig {
        hidden: 64,
        heads: 2,
        kv_heads: 2,
        head_dim: 32,
        ff: 96,
        vocab: 100,
        layers: 2,
        rope_theta: rope_thetas[0],
        eps: 1e-5,
        tied_head: true,
    };
    vec![
        ("multi-head, tied, ragged vocabulary", base),
        (
            "grouped-query 4:1, untied",
            LlamaConfig {
                hidden: 128,
                heads: 4,
                kv_heads: 1,
                ff: 160,
                vocab: 64,
                rope_theta: rope_thetas[1],
                tied_head: false,
                ..base
            },
        ),
        (
            "head width 128, ragged width, untied",
            LlamaConfig {
                hidden: 96,
                heads: 2,
                kv_heads: 1,
                head_dim: 128,
                ff: 200,
                vocab: 77,
                rope_theta: rope_thetas[2],
                tied_head: false,
                ..base
            },
        ),
    ]
}
