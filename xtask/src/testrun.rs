//! Building, listing and running test binaries one test per process: what
//! `cargo xtask sim`, `silicon` and `conformance` share.
//!
//! The binaries are built once and run directly, not through `cargo test`, so a
//! run does not rebuild between tests and a per-test timeout measures the test
//! rather than cargo. One test per process because a card is one physical
//! resource and the simulator is a once-per-process singleton.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::cmd;
use crate::json::{self, Reading};

pub mod pool;

/// A test binary `cargo test --no-run` produced.
#[derive(Clone)]
pub struct Built {
    /// The cargo target name (`step11_burn`, `tensor`).
    pub name: String,
    pub exe: PathBuf,
    /// The directory `cargo test` would run it from: its package's.
    pub dir: PathBuf,
    /// Whether it is a folder of gates (`tests/<name>/main.rs`), each a module of it.
    pub of_gates: bool,
}

/// One test to run.
#[derive(Clone)]
pub struct Selected {
    /// `gate::path::name`, as it is filtered and reported. The gate is the binary, or the module of a folder of
    /// gates: a gate keeps its name when it moves into one.
    pub full: String,
    pub bin: Built,
    /// Its name in the binary.
    pub test: String,
}

impl Selected {
    pub fn new(bin: &Built, test: String) -> Self {
        Selected {
            full: if bin.of_gates {
                test.clone()
            } else {
                format!("{}::{test}", bin.name)
            },
            bin: bin.clone(),
            test,
        }
    }
}

/// Build test binaries and return what cargo reports.
///
/// `select` is the package and feature selection, as `cargo test` arguments
/// (`-p tt-tests --features tt-tests/silicon`).
pub fn build(root: &Path, release: bool, select: &[String]) -> Result<Vec<Built>, String> {
    let mut cargo = cmd::cargo();
    cargo
        .arg("test")
        .args(select)
        // The artifacts come as JSON on stdout, what the compiler says as text on stderr.
        .args(["--no-run", "--message-format=json-render-diagnostics"])
        .args(release.then_some("--release"))
        .current_dir(root)
        .stderr(Stdio::inherit());
    let messages = cmd::text(&mut cargo).map_err(|e| format!("building the test binaries: {e}"))?;
    built(&messages)
}

/// The test binaries among cargo's messages. A program its package's tests run (`tt-mnist`) is built beside them and
/// is none.
fn built(messages: &str) -> Result<Vec<Built>, String> {
    let mut v = Vec::new();
    // What a build script or a macro prints can stand among cargo's own messages, which are objects.
    for line in messages.lines().filter(|l| l.starts_with('{')) {
        let message = json::parse(line).map_err(|e| format!("cargo printed {line:?}: {e}"))?;
        if message["reason"] != "compiler-artifact" || message["profile"]["test"] != true {
            continue;
        }
        if let Some(exe) = message["executable"].as_str() {
            let name = message["target"]["name"].str();
            let source = message["target"]["src_path"].as_str().unwrap_or_default();
            v.push(Built {
                of_gates: Path::new(source).ends_with(format!("tests/{name}/main.rs")),
                name: name.to_string(),
                exe: PathBuf::from(exe),
                dir: Path::new(message["manifest_path"].str())
                    .parent()
                    .ok_or_else(|| format!("cargo names no manifest: {line}"))?
                    .to_path_buf(),
            });
        }
    }
    v.sort_by(|a, b| (&a.name, &a.exe).cmp(&(&b.name, &b.exe)));
    Ok(v)
}

/// A file of integration tests: what the first part of its tests' names says.
pub struct Gate {
    pub name: String,
    pub path: PathBuf,
    /// The binary it is built into: its own, or that of the folder it is in.
    pub binary: String,
}

/// The gates of the crate at `dir`: `tests/<gate>.rs`, and `tests/<folder>/<gate>.rs` of each folder with a `main.rs`.
pub fn gates(dir: &Path) -> Vec<Gate> {
    let sources = |dir: &Path| -> Vec<(String, PathBuf)> {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        let named = entries.filter_map(|e| {
            let p = e.path();
            Some((p.file_stem()?.to_str()?.to_string(), p))
        });
        named.collect()
    };
    let rust = |p: &Path| p.extension().is_some_and(|e| e == "rs");
    let mut found = Vec::new();
    for (name, path) in sources(&dir.join("tests")) {
        if rust(&path) {
            found.push(Gate {
                binary: name.clone(),
                name,
                path,
            });
        } else if path.join("main.rs").exists() {
            let modules = sources(&path)
                .into_iter()
                .filter(|(m, p)| rust(p) && m != "main");
            found.extend(modules.map(|(module, path)| Gate {
                name: module,
                path,
                binary: name.clone(),
            }));
        }
    }
    found.sort_by(|a, b| a.path.cmp(&b.path));
    found
}

/// The test binaries of `crates` the filters can select from, so a filtered run builds only
/// those (linking all of them takes minutes). A filter selects from the binaries of the [`gates`]
/// whose name contains its first `::`-separated part. `None`, build everything,
/// when there are no filters or a filter's first part is in no gate's name: it
/// may be a test path, matched in any binary.
pub fn targets(
    root: &Path,
    crates: &[impl AsRef<Path>],
    filters: &[String],
) -> Option<Vec<String>> {
    if filters.is_empty() {
        return None;
    }
    let all: Vec<Gate> = crates
        .iter()
        .flat_map(|c| gates(&root.join("crates").join(c)))
        .collect();
    let mut want = std::collections::BTreeSet::new();
    for f in filters {
        let gate = f.split("::").next().unwrap_or_default();
        let hits: Vec<&Gate> = all.iter().filter(|g| g.name.contains(gate)).collect();
        if gate.is_empty() || hits.is_empty() {
            return None;
        }
        want.extend(hits.into_iter().map(|g| g.binary.clone()));
    }
    Some(want.into_iter().collect())
}

/// The tests in a binary, without the `#[ignore]` ones unless `include_ignored`.
pub fn list(exe: &Path, include_ignored: bool) -> Result<Vec<String>, String> {
    let mut all = run_list(exe, false)?;
    if !include_ignored {
        let ignored = run_list(exe, true)?;
        all.retain(|t| !ignored.contains(t));
    }
    Ok(all)
}

/// [`list`] for every binary, several at a time (each is two process starts, and a
/// selection is a few hundred binaries); the result is in `bins`' order.
pub fn list_all(bins: &[Built], include_ignored: bool) -> Result<Vec<Vec<String>>, String> {
    let next = AtomicUsize::new(0);
    type Listed = Option<Result<Vec<String>, String>>;
    let lists: Mutex<Vec<Listed>> = Mutex::new(bins.iter().map(|_| None).collect());
    let jobs = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    std::thread::scope(|scope| {
        for _ in 0..jobs.min(bins.len()) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::SeqCst);
                let Some(b) = bins.get(i) else {
                    return;
                };
                let l = list(&b.exe, include_ignored);
                lists.lock().unwrap()[i] = Some(l);
            });
        }
    });
    lists
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|l| l.expect("every binary was listed"))
        .collect()
}

fn run_list(exe: &Path, ignored_only: bool) -> Result<Vec<String>, String> {
    let mut binary = Command::new(exe);
    binary.args(["--list", "--format", "terse"]);
    if ignored_only {
        binary.arg("--ignored");
    }
    let tests = cmd::text(&mut binary)
        .map_err(|e| format!("listing the tests of {}: {e}", exe.display()))?;
    Ok(tests
        .lines()
        .filter_map(|l| l.strip_suffix(": test"))
        .map(str::to_string)
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Fail,
    Timeout,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(match self {
            Verdict::Pass => "PASS",
            Verdict::Fail => "FAIL",
            Verdict::Timeout => "TIMEOUT",
        })
    }
}

/// Run one test of `exe` in its own process, on one thread, from `dir`, with
/// `env` added; stdout and stderr go to `out_path`.
pub fn run_one(
    exe: &Path,
    test: &str,
    dir: &Path,
    env: &[(&str, String)],
    timeout: Duration,
    out_path: &Path,
) -> Result<Verdict, String> {
    let out = File::create(out_path).map_err(|e| format!("{}: {e}", out_path.display()))?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    // Its own process group: the gates do their device work in a forked child
    // (`tt_ttsim::fork_scope`), and a timeout that killed only the process it spawned left that
    // child running, still holding the card, until the next run found it "in use".
    use std::os::unix::process::CommandExt;
    let mut child = Command::new(exe)
        .process_group(0)
        .args([
            test,
            "--exact",
            "--test-threads=1",
            "--include-ignored",
            "--nocapture",
        ])
        .envs(env.iter().map(|(k, v)| (*k, v)))
        // As cargo sets it for a test; this program's own would name xtask.
        .env("CARGO_MANIFEST_DIR", dir)
        .current_dir(dir)
        .stdout(out)
        .stderr(err)
        .spawn()
        .map_err(|e| format!("{}: {e}", exe.display()))?;
    // Waited for on another thread, so the verdict comes the moment the test exits
    // rather than at the next poll.
    let pid = child.id();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(child.wait());
    });
    let verdict = match recv_while_running(&rx, timeout) {
        Ok(status) => {
            if status.map_err(|e| e.to_string())?.success() {
                Verdict::Pass
            } else {
                Verdict::Fail
            }
        }
        Err(RecvTimeoutError::Timeout) => {
            // A process blocked in an MMIO read against a hung NoC may not die;
            // the verdict is recorded either way, and the log already says START.
            // The test leads its own group, so this kills it too.
            kill_group(pid);
            let _ = rx.recv();
            // The leader's exit is not the group's: a forked child still tearing down its
            // mappings holds the card, and the next gate's attach found it "in use"
            // (`1793550655`).
            wait_group_gone(pid, Duration::from_secs(30));
            Verdict::Timeout
        }
        Err(RecvTimeoutError::Disconnected) => return Err("the test's waiter thread died".into()),
    };
    if let Ok(f) = File::open(out_path) {
        let _ = f.sync_all();
    }
    Ok(verdict)
}

/// How long one wait for the test lasts: past it, a wait that comes back much later was stopped.
const STEP: Duration = Duration::from_millis(500);
/// A late wake-up still counted in full: a busy host may delay one this much.
const LATE: Duration = Duration::from_secs(2);

/// What a wait that took `gap` counts against a test's limit: all of it, up to `STEP + LATE`.
/// Longer, this process was stopped (a host wrapper's SIGSTOP, which stops the test with it, or
/// a suspend), and that time is not the test's.
fn counted(gap: Duration) -> Duration {
    gap.min(STEP + LATE)
}

/// `rx.recv_timeout(limit)`, with `limit` counted only while this process runs: a wrapper that
/// paused a conformance run for ~4 minutes timed out seven tests it had started (run
/// `1797950509`), which passed in seconds alone (`1797952023`).
fn recv_while_running<T>(rx: &mpsc::Receiver<T>, limit: Duration) -> Result<T, RecvTimeoutError> {
    let mut ran = Duration::ZERO;
    loop {
        let left = limit.saturating_sub(ran);
        if left.is_zero() {
            return Err(RecvTimeoutError::Timeout);
        }
        let since = Instant::now();
        match rx.recv_timeout(left.min(STEP)) {
            Err(RecvTimeoutError::Timeout) => ran += counted(since.elapsed()),
            other => return other,
        }
    }
}

/// SIGKILL every process in the group `pgid` leads (the test and any child it forked).
fn kill_group(pgid: u32) {
    let _ = Command::new("kill")
        .args(["-KILL", "--"])
        .arg(format!("-{pgid}"))
        .status();
}

/// Wait until no process of group `pgid` is left (`kill -0` on the group fails), or `most`.
fn wait_group_gone(pgid: u32, most: Duration) {
    let start = std::time::Instant::now();
    while start.elapsed() < most {
        let alive = Command::new("kill")
            .args(["-0", "--"])
            .arg(format!("-{pgid}"))
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !alive {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A binary that cannot list its tests is an error: taken for one without any, its tests would leave the
    /// selection unseen.
    #[test]
    fn a_binary_that_cannot_list_its_tests_is_an_error() {
        let this = std::env::current_exe().unwrap();
        let name = "testrun::tests::a_binary_that_cannot_list_its_tests_is_an_error";
        assert!(list(&this, false).unwrap().iter().any(|t| t == name));
        let e = list(Path::new("/bin/false"), false).unwrap_err();
        assert!(e.contains("/bin/false"), "{e}");
    }

    /// Of what cargo builds only the tests' binaries are run, not a program beside them.
    #[test]
    fn only_test_binaries_are_taken_from_cargos_messages() {
        let artifact = |name: &str, test: bool, exe: &str| {
            format!(
                r#"{{"reason":"compiler-artifact","manifest_path":"/w/crates/a/Cargo.toml","target":{{"name":"{name}"}},"profile":{{"test":{test}}},"executable":{exe}}}"#
            )
        };
        let messages = [
            "a macro's own line".to_string(),
            artifact("lib", false, "null"),
            artifact("program", false, r#""/w/target/program""#),
            artifact("step2", true, r#""/w/target/step2""#),
            artifact("step1", true, r#""/w/target/step1""#),
            r#"{"reason":"build-finished","success":true}"#.to_string(),
        ];
        let built = built(&messages.join("\n")).unwrap();
        let names: Vec<&str> = built.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["step1", "step2"]);
        assert_eq!(built[0].exe, Path::new("/w/target/step1"));
        assert_eq!(built[0].dir, Path::new("/w/crates/a"));
    }

    /// A gate has the same name in a folder of gates as in a binary of its own, and a filter on it builds the folder.
    #[test]
    fn a_gate_keeps_its_name_in_a_folder_of_gates() {
        let root = std::env::temp_dir().join(format!("xtask-gates-{}", std::process::id()));
        let tests = root.join("crates/a/tests");
        for f in [
            "step1_alone.rs",
            "isa/main.rs",
            "isa/step2_moved.rs",
            "help/mod.rs",
        ] {
            let p = tests.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, "").unwrap();
        }
        let wanted = |filter: &str| targets(&root, &["a"], &[filter.to_string()]);
        assert_eq!(wanted("step2_"), Some(vec!["isa".to_string()]));
        assert_eq!(
            wanted("step1_alone::x"),
            Some(vec!["step1_alone".to_string()])
        );
        assert_eq!(wanted("mod"), None, "a helper is no gate");
        std::fs::remove_dir_all(&root).unwrap();

        let artifact = |name: &str, source: &str| {
            format!(
                r#"{{"reason":"compiler-artifact","manifest_path":"/w/a/Cargo.toml","target":{{"name":"{name}","src_path":"/w/a/{source}"}},"profile":{{"test":true}},"executable":"/w/{name}"}}"#
            )
        };
        let messages = [
            artifact("isa", "tests/isa/main.rs"),
            artifact("step1_alone", "tests/step1_alone.rs"),
        ];
        let bins = built(&messages.join("\n")).unwrap();
        let full = |i: usize, test: &str| Selected::new(&bins[i], test.into()).full;
        assert_eq!(full(0, "step2_moved::a_test"), "step2_moved::a_test");
        assert_eq!(full(1, "a_test"), "step1_alone::a_test");
    }

    /// A wait counts in full while it runs, late wake-ups included, and a stop counts no more than one step.
    #[test]
    fn a_stopped_wait_counts_one_step() {
        assert_eq!(
            counted(Duration::from_millis(500)),
            Duration::from_millis(500)
        );
        assert_eq!(
            counted(Duration::from_millis(2400)),
            Duration::from_millis(2400)
        );
        assert_eq!(counted(Duration::from_secs(232)), STEP + LATE);
    }

    /// The limit still holds while the process runs: a test that answers after the limit times out,
    /// one that answers before it does not.
    #[test]
    fn a_running_wait_still_times_out() {
        let answer_after = |d: Duration| {
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                std::thread::sleep(d);
                let _ = tx.send(());
            });
            rx
        };
        let rx = answer_after(Duration::from_millis(1500));
        assert_eq!(
            recv_while_running(&rx, Duration::from_secs(1)),
            Err(RecvTimeoutError::Timeout)
        );
        let rx = answer_after(Duration::from_millis(700));
        assert_eq!(recv_while_running(&rx, Duration::from_secs(2)), Ok(()));
    }

    /// A timeout must take the test's forked children with it: the gates fork their device work, and
    /// a survivor keeps the card "in use" for the next run.
    #[test]
    fn a_timeout_kills_the_forked_child_too() {
        let dir = std::env::temp_dir().join(format!("xtask-timeout-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake-test.sh");
        let pid_file = dir.join("child.pid");
        let text = dir.join("fake-test.txt");
        let lines = format!(
            "#!/bin/sh\nsleep 300 &\necho $! > {}\nsleep 300\n",
            pid_file.display()
        );
        std::fs::write(&text, lines).unwrap();
        // Another process makes the script. Were it open for writing in this one, a child that
        // another test starts meanwhile would hold it open too, and it would not run: "Text file
        // busy".
        let made = Command::new("install")
            .args(["-m", "755"])
            .args([&text, &script])
            .status()
            .unwrap();
        assert!(made.success());

        let verdict = run_one(
            &script,
            "ignored",
            &dir,
            &[],
            Duration::from_millis(1500),
            &dir.join("out.txt"),
        )
        .unwrap();
        assert!(matches!(verdict, Verdict::Timeout));

        let child: u32 = std::fs::read_to_string(&pid_file)
            .expect("the script started its child before the deadline")
            .trim()
            .parse()
            .unwrap();
        // `kill -0` succeeds only for a live process (a reaped one has no entry; a zombie of ours
        // would, but the child's parent was the script, which is gone, so init reaps it). No
        // grace period: `run_one` returns only once the group is gone.
        let alive = Command::new("kill")
            .args(["-0", &child.to_string()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!alive, "the forked child {child} survived the timeout");
    }
}
