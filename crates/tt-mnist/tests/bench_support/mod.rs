//! What the training benchmarks share: running `tt-mnist` and reading its times.

use std::process::Command;

/// The card `cargo xtask silicon` names (`TT_SILICON_DEVICE`), else 0.
fn card() -> String {
    std::env::var("TT_SILICON_DEVICE").unwrap_or_else(|_| "0".into())
}

pub fn tt_mnist(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_tt-mnist"))
        .args(["--card", &card()])
        .args(args)
        .output()
        .expect("running tt-mnist");
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "tt-mnist {args:?} failed:\n{text}");
    text
}

/// `(median, p10, p90)`.
fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).expect("a sample is NaN"));
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    (at(0.5), at(0.1), at(0.9))
}

/// A `MEASURE` line and its `BENCH` record, in `tt_tests::bench`'s format.
pub fn report(key: &str, samples: Vec<f64>) {
    let n = samples.len();
    let (median, p10, p90) = stats(samples);
    println!("MEASURE [host] {key:<44} {median:>10.3} ms (p10 {p10:.3}, p90 {p90:.3}, n {n})");
    println!(
        "BENCH {{\"kind\":\"result\",\"key\":\"{key}\",\"unit\":\"ms\",\"timed\":\"host\",\
         \"median\":{median},\"p10\":{p10},\"p90\":{p90},\"n\":{n}}}"
    );
}

/// Milliseconds a step from a `937 training steps   787.31ms  (0.8 ms/step; first 41ms, then 0.80 ms/step)`
/// line: the steps after the first, as the transformer's row is (the first builds programs and, traced,
/// captures and measures its products' blocks). From the line's times, which keep the digits that its
/// milliseconds a step are rounded to.
pub fn ms_per_step(line: &str) -> f64 {
    let words: Vec<&str> = line.split_whitespace().collect();
    let steps: f64 = words[0].parse().expect("a step count");
    let total = ms(words[3]);
    match line
        .split("first ")
        .nth(1)
        .and_then(|r| r.split(',').next())
    {
        Some(first) => (total - ms(first)) / (steps - 1.0),
        None => total / steps,
    }
}

/// A `Duration` as `{:.2?}` prints it, in milliseconds.
fn ms(printed: &str) -> f64 {
    let units = [("ms", 1.0), ("µs", 1e-3), ("ns", 1e-6), ("s", 1e3)];
    let (number, unit) = units
        .iter()
        .find_map(|(u, by)| Some((printed.strip_suffix(u)?, by)))
        .expect("a time with its unit");
    number.parse::<f64>().expect("a time") * unit
}

pub const RUNS: usize = 3;
