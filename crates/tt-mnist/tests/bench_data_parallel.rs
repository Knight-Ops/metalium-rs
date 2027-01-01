//! `tt-mnist`'s data-parallel training on two cards over Ethernet, for `cargo xtask bench --device all`: as `bench_training.rs`
//! for one card. The cards' test accuracy is held to burn-flex's within a point, and the transformer's final loss
//! within 0.01.

mod bench_support;

use bench_support::{ms_per_step, report, tt_mnist, RUNS};

/// Two cards, a replica on each, their gradients exchanged over Ethernet.
const DATA_PARALLEL: [&str; 4] = ["--host", "--data-parallel", "0,1", "--ethernet"];

#[test]
#[ignore = "a benchmark of two cards: cargo xtask bench --device all --filter bench_data_parallel"]
fn mnist() {
    let (mut card, mut host) = (Vec::new(), Vec::new());
    for _ in 0..RUNS {
        let mut args = DATA_PARALLEL.to_vec();
        args.push("--resident-data");
        let out = tt_mnist(&args);
        let steps: Vec<f64> = out
            .lines()
            .filter(|l| l.contains("training steps"))
            .map(ms_per_step)
            .collect();
        let accuracy: Vec<f64> = out
            .lines()
            .filter(|l| l.contains("test accuracy"))
            .filter_map(|l| l.split_whitespace().last())
            .filter_map(|a| a.trim_end_matches('%').parse().ok())
            .collect();
        assert_eq!(
            (steps.len(), accuracy.len()),
            (2, 2),
            "the cards' and burn-flex's runs:\n{out}"
        );
        assert!(
            (accuracy[0] - accuracy[1]).abs() < 1.0,
            "test accuracy {}% on the cards, {}% on burn-flex\n{out}",
            accuracy[0],
            accuracy[1]
        );
        card.push(steps[0]);
        host.push(steps[1]);
    }
    report(
        "tt-mnist MNIST 784-512-256-10 data parallel, two cards",
        card,
    );
    report(
        "tt-mnist MNIST 784-512-256-10 data parallel, burn-flex",
        host,
    );
}

#[test]
#[ignore = "a benchmark of two cards: cargo xtask bench --device all --filter bench_data_parallel"]
fn transformer() {
    let (mut card, mut host) = (Vec::new(), Vec::new());
    for _ in 0..RUNS {
        let mut args = vec!["--model", "transformer"];
        args.extend(DATA_PARALLEL);
        let out = tt_mnist(&args);
        let number = |who: &str, by: &str, at: usize| -> f64 {
            out.lines()
                .filter(|l| l.contains(who))
                .find_map(|l| {
                    l.split(by)
                        .nth(at)?
                        .split_whitespace()
                        .next()?
                        .trim_end_matches(',')
                        .parse()
                        .ok()
                })
                .unwrap_or_else(|| panic!("{who}:\n{out}"))
        };
        card.push(number("ms/step   first step", ")", 1));
        host.push(number("burn-flex (host)", ")", 1));
        // `loss (rank 0)  cards a -> b, burn-flex c -> d`
        let (on_cards, on_host) = (
            number("loss (rank 0)", "->", 1),
            number("loss (rank 0)", "->", 2),
        );
        assert!(
            (on_cards - on_host).abs() < 0.01,
            "the final loss {on_cards} against burn-flex's {on_host}"
        );
    }
    report("tt-mnist transformer data parallel, two cards", card);
    report("tt-mnist transformer data parallel, burn-flex", host);
}
