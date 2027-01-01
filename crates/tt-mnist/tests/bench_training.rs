//! `tt-mnist`'s training benchmarks on a card, for `cargo xtask bench` (ignored: a card, and
//! `cargo xtask bench` runs the ignored tests): the binary run as a user runs it, three times each, its card's and burn-flex's
//! milliseconds a step printed as `MEASURE` and `BENCH` lines that `cargo xtask bench` collects.
//!
//! The scoreboard's tt-mnist rows were carried forward unmeasured for three weeks while two
//! commits made untraced training up to ten times slower (`docs/learnings/performance-log.md`,
//! "The tt-mnist regression found"); these are its rows' command, run with the other benchmarks.
//!
//! Each run's output is validated: MNIST's test accuracy on the card at least 90% and its loss
//! curve agreeing with burn-flex's (the binary checks ten checkpoints), the transformer's final
//! loss on the card within 0.01 of burn-flex's.

mod bench_support;

use bench_support::{ms_per_step, report, tt_mnist, RUNS};

fn mnist(key: &str, extra: &[&str]) {
    let (mut card, mut host) = (Vec::new(), Vec::new());
    for _ in 0..RUNS {
        let mut args = vec!["--host"];
        args.extend_from_slice(extra);
        let out = tt_mnist(&args);
        let steps: Vec<&str> = out
            .lines()
            .filter(|l| l.contains("training steps"))
            .collect();
        assert_eq!(steps.len(), 2, "the card's and burn-flex's runs:\n{out}");
        card.push(ms_per_step(steps[0]));
        host.push(ms_per_step(steps[1]));
        let accuracy: f64 = out
            .lines()
            .find(|l| l.contains("test accuracy"))
            .and_then(|l| l.split_whitespace().last())
            .and_then(|a| a.trim_end_matches('%').parse().ok())
            .expect("the card's test accuracy");
        // One epoch takes the CNN to 78.7% on burn-flex, and the MLPs past 90%.
        let floor = if extra.contains(&"cnn") { 75.0 } else { 90.0 };
        assert!(accuracy >= floor, "{key}: test accuracy {accuracy}%\n{out}");
        assert!(
            out.contains("loss curves agree"),
            "{key}: the loss curves disagree\n{out}"
        );
    }
    report(&format!("tt-mnist {key} training, card"), card);
    report(&format!("tt-mnist {key} training, burn-flex"), host);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn mnist_784_128_10() {
    mnist("MNIST 784-128-10", &["--hidden", "128"]);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn mnist_default() {
    mnist("MNIST 784-512-256-10", &[]);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn mnist_cnn() {
    mnist("MNIST CNN", &["--model", "cnn"]);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn mnist_default_fused() {
    mnist("MNIST 784-512-256-10 fused", &["--fusion", "--train-trace"]);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn transformer() {
    transformer_with("transformer", &[]);
}

#[test]
#[ignore = "a card benchmark: cargo xtask bench --filter bench_training"]
fn transformer_fused() {
    transformer_with("transformer fused", &["--fusion", "--train-trace"]);
}

fn transformer_with(key: &str, extra: &[&str]) {
    let (mut card, mut host) = (Vec::new(), Vec::new());
    for _ in 0..RUNS {
        let mut args = vec!["--model", "transformer"];
        args.extend_from_slice(extra);
        let out = tt_mnist(&args);
        let ms = |who: &str| -> f64 {
            out.lines()
                .find(|l| l.contains(who) && l.contains("ms/step"))
                .and_then(|l| l.split_whitespace().nth(2))
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("{who}'s time a step:\n{out}"))
        };
        card.push(ms("burn-tt (card)"));
        host.push(ms("burn-flex (host)"));
        // `loss  card a -> b, host c -> d`
        let finals: Vec<f64> = out
            .lines()
            .find(|l| l.trim_start().starts_with("loss") && l.contains("host"))
            .map(|l| {
                l.split(',')
                    .filter_map(|part| part.split("->").nth(1)?.trim().parse().ok())
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(finals.len(), 2, "the card's and burn-flex's losses:\n{out}");
        assert!(
            (finals[0] - finals[1]).abs() < 0.01,
            "the card's final loss {} against burn-flex's {}",
            finals[0],
            finals[1]
        );
    }
    report(&format!("tt-mnist {key} training, card"), card);
    report(&format!("tt-mnist {key} training, burn-flex"), host);
}
