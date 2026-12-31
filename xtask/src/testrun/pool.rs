//! Many tests at a time, each in its own process, the slowest of the last run first.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{run_one, Selected, Verdict};
use crate::silicon::Log;
use crate::util::unix_secs;

/// A test that was run.
pub struct Ran {
    /// `binary::path::name`.
    pub full: String,
    pub verdict: Verdict,
    pub secs: f64,
    /// What it printed.
    pub out: PathBuf,
}

/// Each test's last time, from [`write_times`]; empty when there is none.
pub fn read_times(path: &Path) -> BTreeMap<String, f64> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (name, secs) = l.split_once('\t')?;
            Some((name.to_string(), secs.parse().ok()?))
        })
        .collect()
}

/// Record the time of each test that `ran`, for the next run's order. Best effort: a run without it
/// is only slower.
pub fn write_times<'a>(path: &Path, ran: impl IntoIterator<Item = (&'a str, f64)>) {
    let mut times = read_times(path);
    times.extend(ran.into_iter().map(|(full, secs)| (full.to_string(), secs)));
    let text: String = times
        .iter()
        .map(|(name, secs)| format!("{name}\t{secs:.2}\n"))
        .collect();
    let _ = fs::write(path, text);
}

/// The order to start the selection in: longest last time first, a test with none
/// after them in suite order. Results and outputs keep suite order regardless.
pub fn slowest_first(selection: &[Selected], times: &BTreeMap<String, f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..selection.len()).collect();
    order.sort_by(|&a, &b| {
        let t = |i: usize| times.get(&selection[i].full).copied().unwrap_or(0.0);
        t(b).total_cmp(&t(a))
    });
    order
}

/// How a selection is run.
pub struct Pool<'a> {
    /// Tests at a time.
    pub jobs: usize,
    /// Added to each test's environment.
    pub env: Vec<(&'static str, String)>,
    /// The time a test has.
    pub limit: &'a (dyn Fn(&str) -> Duration + Sync),
    /// Gets a file a test, with what it printed.
    pub out_dir: &'a Path,
    pub log: Option<&'a Mutex<Log>>,
    /// Name each failure when it happens, for a run in which none is expected.
    pub tell_failures: bool,
}

impl Pool<'_> {
    /// Run `selection`, starting its tests in `order`; the results are in `selection`'s order.
    pub fn run(&self, selection: &[Selected], order: &[usize]) -> Vec<Ran> {
        let next = AtomicUsize::new(0);
        let done = AtomicUsize::new(0);
        let results: Mutex<Vec<Option<Ran>>> =
            Mutex::new((0..selection.len()).map(|_| None).collect());
        let mut env: Vec<(&str, String)> = self.env.clone();
        // One test per CPU already: burn-flex's rayon pool in each would make that N x N threads.
        if self.jobs > 1 {
            env.push(("RAYON_NUM_THREADS", "1".into()));
        }
        std::thread::scope(|scope| {
            for _ in 0..self.jobs.min(selection.len()) {
                scope.spawn(|| loop {
                    let Some(&i) = order.get(next.fetch_add(1, Ordering::SeqCst)) else {
                        return;
                    };
                    let ran = self.run_test(i, &selection[i], &env);
                    if self.tell_failures && ran.verdict != Verdict::Pass {
                        println!("{:<7} {:>7.1}s  {}", ran.verdict, ran.secs, ran.full);
                    }
                    results.lock().unwrap()[i] = Some(ran);
                    let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                    if n % 200 == 0 || n == selection.len() {
                        println!("  {n}/{}", selection.len());
                    }
                });
            }
        });
        results
            .into_inner()
            .unwrap()
            .into_iter()
            .map(|r| r.expect("every test ran"))
            .collect()
    }

    /// Run the selection's test `i`.
    fn run_test(&self, i: usize, test: &Selected, env: &[(&str, String)]) -> Ran {
        let Selected { full, bin, test } = test;
        // Long names are cut, and the index keeps them distinct.
        let stem: String = full.replace("::", "__").chars().take(150).collect();
        let out = self.out_dir.join(format!("{i:04}-{stem}.txt"));
        let started = Instant::now();
        let note = |line: String| {
            if let Some(log) = self.log {
                let _ = log.lock().unwrap().line(&format!("{} {line}", unix_secs()));
            }
        };
        note(format!("START {full}"));
        let verdict = run_one(&bin.exe, test, &bin.dir, env, (self.limit)(full), &out)
            // A harness failure is not a pass, and its reason is all there is to read.
            .unwrap_or_else(|e| {
                let _ = fs::write(&out, format!("the test did not run: {e}\n"));
                Verdict::Fail
            });
        let secs = started.elapsed().as_secs_f64();
        note(format!("END {full} {verdict} {secs:.2}s"));
        Ran {
            full: full.clone(),
            verdict,
            secs,
            out,
        }
    }
}

/// The `n` slowest of `ran`, the slowest first.
pub fn slowest(ran: &[Ran], n: usize) -> Vec<&Ran> {
    let mut by_time: Vec<&Ran> = ran.iter().collect();
    by_time.sort_by(|a, b| b.secs.total_cmp(&a.secs));
    by_time.truncate(n);
    by_time
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testrun::Built;

    fn test(exe: &str, name: &str) -> Selected {
        let bin = Built {
            name: "bin".into(),
            exe: exe.into(),
            dir: std::env::temp_dir(),
            of_gates: false,
        };
        Selected::new(&bin, name.into())
    }

    /// Whatever order the tests start in, each result stands where its test does, and a program that
    /// cannot be started is a failure that says so.
    #[test]
    fn results_keep_the_selections_order() {
        let dir = std::env::temp_dir().join(format!("xtask-pool-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let tests = [
            test("/bin/true", "a"),
            test("/bin/false", "b"),
            test("/no/such/program", "c"),
            test("/bin/true", "d"),
        ];
        let pool = Pool {
            jobs: 3,
            env: Vec::new(),
            limit: &|_| Duration::from_secs(60),
            out_dir: &dir,
            log: None,
            tell_failures: false,
        };
        let ran = pool.run(&tests, &[3, 2, 0, 1]);
        let said = fs::read_to_string(&ran[2].out).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let got: Vec<_> = ran.iter().map(|r| (r.full.as_str(), r.verdict)).collect();
        assert_eq!(
            got,
            [
                ("bin::a", Verdict::Pass),
                ("bin::b", Verdict::Fail),
                ("bin::c", Verdict::Fail),
                ("bin::d", Verdict::Pass)
            ]
        );
        assert!(said.contains("/no/such/program"), "{said}");
    }

    /// A run's times are kept beside those of tests it did not run, and order the next.
    #[test]
    fn the_slowest_of_the_last_run_start_first() {
        let path = std::env::temp_dir().join(format!("xtask-times-{}.tsv", std::process::id()));
        write_times(&path, [("bin::a", 1.0), ("bin::b", 9.0)]);
        write_times(&path, [("bin::a", 20.0)]);
        let times = read_times(&path);
        fs::remove_file(&path).unwrap();
        let tests = [
            test("", "new"),
            test("", "b"),
            test("", "a"),
            test("", "newer"),
        ];
        assert_eq!(slowest_first(&tests, &times), [2, 1, 0, 3]);
    }
}
