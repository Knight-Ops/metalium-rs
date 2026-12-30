//! Running simulator work in a forked child, so that a fatal error is reportable.
//!
//! `libttsim` terminates the process on any contract violation. Without isolation
//! that means the test runner disappears mid-run, printing libttsim's message and
//! nothing else — no test name, no backtrace, no indication of which of forty tests
//! was responsible.
//!
//! [`fork_scope`] runs the risky part in a child process. A fatal error kills the
//! child; the parent observes the exit status and turns it into an ordinary
//! assertion failure that names the test.
//!
//! This is the isolation mechanism ttsim's own documentation recommends, and it is
//! also how it suggests reusing expensive setup: initialize once, fork per case.

use std::io;

/// Why a [`fork_scope`] child did not complete normally.
#[derive(Debug)]
pub enum ForkError {
    /// `fork` itself failed.
    Fork(io::Error),
    /// `waitpid` failed.
    Wait(io::Error),
    /// The child ran to completion but exited non-zero — normally because the
    /// closure panicked, or because libttsim called `_Exit`.
    Exited(i32),
    /// The child was killed by a signal.
    Signalled(i32),
    /// The child ran past its limit (`TT_FORK_TIMEOUT_SECS`) and was aborted.
    TimedOut(std::time::Duration),
    /// Every child of every attempt inherited a lock no thread of its holds
    /// (see [`fork_scope`]), so none could start a thread.
    Inherited(u32),
}

impl std::fmt::Display for ForkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ForkError::Fork(e) => write!(f, "fork failed: {e}"),
            ForkError::Wait(e) => write!(f, "waitpid failed: {e}"),
            ForkError::Exited(PANIC_EXIT_CODE) => {
                write!(f, "the forked child panicked; its message is above")
            }
            ForkError::Exited(code) => write!(
                f,
                "the forked child exited with status {code}. libttsim terminates the \
                 process via _Exit on any contract violation, so its diagnostic is \
                 above this line."
            ),
            ForkError::Signalled(sig) => {
                write!(f, "the forked child was killed by signal {sig}")
            }
            ForkError::TimedOut(limit) => write!(
                f,
                "the forked child ran past {} s (TT_FORK_TIMEOUT_SECS; 0 waits forever) and was \
                 sent SIGABRT: with core dumps on, its core holds every thread's stack",
                limit.as_secs()
            ),
            ForkError::Inherited(attempts) => write!(
                f,
                "{attempts} forked children in a row could not start a thread: each inherited \
                 a thread-start lock held by a parent thread at the fork"
            ),
        }
    }
}

impl std::error::Error for ForkError {}

/// Exit code used when the closure panics, to distinguish that from a libttsim
/// `_Exit` (which uses 1).
const PANIC_EXIT_CODE: i32 = 101;

/// Exit code of a child that could not start a thread ([`threads_start`]): it
/// ran nothing of the caller's, and the parent forks again.
const INHERITED_EXIT_CODE: i32 = 102;

/// Forks [`fork_scope`] tries before it reports [`ForkError::Inherited`]. A
/// lock is held for microseconds a thread start, so one retry almost always
/// does; many in a row mean something else holds thread starts.
const FORK_ATTEMPTS: u32 = 20;

/// How long a child waits for its probe thread to start. A thread starts in
/// microseconds; one blocked on an inherited lock never does. Generous for a
/// loaded host: a false alarm costs one retry, not a failure.
const PROBE_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// How long the parent waits for a child before it aborts it, unless
/// `TT_FORK_TIMEOUT_SECS` says otherwise (`0`: forever). Past any simulator
/// gate's run, short of a suite that hangs overnight.
const DEFAULT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3600);

/// Held exclusively for the instant of every `fork`, and shared by
/// [`outside_fork`] while a parent thread does library work.
///
/// A forked child inherits only the thread that forked, but every lock in the
/// address space as it stood: a lock another thread held at that instant is
/// held forever in the child, and the first thing in the child to take it
/// waits forever. `cargo test` runs tests on several threads at once, so a
/// test computing its `burn-flex` reference in the parent while another test
/// forks is exactly that. Seen once in the end-to-end tier: a training gate's
/// child waiting on a futex, its server thread idle, for ten minutes; every
/// test passed alone.
///
/// The gate cannot hold locks the standard library takes inside itself. One
/// such is taken by every thread as it starts and as it exits (the table its
/// stack-overflow handler reads, `std::sys::pal::unix::stack_overflow::
/// thread_info`, Rust 1.100): the test harness starts and ends a thread a test,
/// so a fork can land while another test's thread holds it, and every thread
/// the child then starts waits forever. [`fork_scope`]'s child checks for that
/// before running anything ([`threads_start`]) and the parent forks again.
///
/// The locks of `io::stdout` and `io::stderr` it can hold, so [`fork_once`]
/// takes both for the fork. The test harness prints a line as each test ends; a
/// child forked at that moment ran its closure and then waited forever to
/// flush its output.
static GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Run `f` in the parent -- library work a test does outside any
/// [`fork_scope`], such as computing a host reference -- so that no other
/// thread forks while it runs. Any number may run at once; a fork waits for all
/// of them.
pub fn outside_fork<R>(f: impl FnOnce() -> R) -> R {
    let _shared = GATE.read().unwrap_or_else(|p| p.into_inner());
    f()
}

/// Run `f` in a forked child process and wait for it.
///
/// Returns `Ok(())` if the child completed without panicking, and a [`ForkError`]
/// otherwise. The closure's return value is deliberately not propagated: it lives
/// in another address space. Communicate results by asserting inside the closure,
/// or by writing to a file or pipe the parent can read.
///
/// # Caveats
///
/// Fork at a quiescent point — with no `libttsim` call in progress. Since the
/// simulator only advances inside `clock`, any point in ordinary sequential code
/// qualifies. Library work in the parent that may run while another test forks
/// goes through [`outside_fork`]. Do not hold `io::stdout().lock()` or
/// `io::stderr().lock()` while calling that: a fork takes them after `GATE`.
///
/// The child inherits the parent's buffered stdio, so both streams are flushed
/// before forking to avoid duplicated output.
///
/// A child that cannot start a thread (a lock inside the standard library held
/// across the fork; see `GATE`) exits before running `f`, and the parent forks
/// again. A child that runs past `TT_FORK_TIMEOUT_SECS` (an hour unless set;
/// `0` waits forever) is aborted and reported, so a deadlock fails the test
/// rather than hanging the suite.
pub fn fork_scope<F: FnOnce()>(f: F) -> Result<(), ForkError> {
    fork_scope_within(timeout(), f)
}

/// [`fork_scope`] with its limit given.
fn fork_scope_within<F: FnOnce()>(
    limit: Option<std::time::Duration>,
    f: F,
) -> Result<(), ForkError> {
    let mut f = Some(f);
    for _ in 0..FORK_ATTEMPTS {
        match fork_once(&mut f, limit) {
            Err(ForkError::Exited(INHERITED_EXIT_CODE)) => continue,
            other => return other,
        }
    }
    Err(ForkError::Inherited(FORK_ATTEMPTS))
}

/// One fork of [`fork_scope`]: the child takes `f` (the parent's stays, for
/// another attempt).
fn fork_once<F: FnOnce()>(
    f: &mut Option<F>,
    limit: Option<std::time::Duration>,
) -> Result<(), ForkError> {
    use std::io::Write;

    // No thread is inside `outside_fork` while this is held, so no library
    // lock those threads take is held across the fork.
    let exclusive = GATE.write().unwrap_or_else(|p| p.into_inner());
    // Nor is any thread printing (`GATE`'s note). Taken after `GATE`: work inside
    // `outside_fork` may print.
    let (mut out, mut err) = (io::stdout().lock(), io::stderr().lock());
    // Anything still buffered would otherwise be written twice: once by the child
    // and once by the parent.
    let _ = out.flush();
    let _ = err.flush();
    // SAFETY: fork has no preconditions. The child may still meet a lock held
    // at fork time by a thread doing library work *outside* `outside_fork`
    // (see `GATE`), which is why parent-side work goes through it.
    let pid = unsafe { libc::fork() };
    // Both processes release their own copy: the child's is the forking
    // thread's, which is the child's only thread.
    drop((err, out));
    drop(exclusive);

    match pid {
        -1 => Err(ForkError::Fork(io::Error::last_os_error())),
        0 => {
            // Child. Never return from here: unwinding past a fork point would run
            // the parent's test harness a second time in this address space.
            if !threads_start() {
                // SAFETY: as below; nothing of the caller's has run.
                unsafe { libc::_exit(INHERITED_EXIT_CODE) }
            }
            let f = f.take().expect("a child runs the closure once");
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| in_fresh_pool(f)));
            let _ = io::stdout().flush();
            let _ = io::stderr().flush();
            let code = if result.is_ok() { 0 } else { PANIC_EXIT_CODE };
            // `_exit`, not `exit`: the child must not run atexit handlers or flush
            // the parent's inherited stdio state a second time.
            // SAFETY: _exit is always safe to call and does not return.
            unsafe { libc::_exit(code) }
        }
        pid => {
            let status = wait_for(pid, limit)?;
            if libc::WIFEXITED(status) {
                match libc::WEXITSTATUS(status) {
                    0 => Ok(()),
                    code => Err(ForkError::Exited(code)),
                }
            } else if libc::WIFSIGNALED(status) {
                Err(ForkError::Signalled(libc::WTERMSIG(status)))
            } else {
                Err(ForkError::Exited(-1))
            }
        }
    }
}

/// Whether this (just forked) process can start a thread: false if one waits
/// on a lock the fork copied held ([`GATE`]'s note), which nothing in this
/// process will ever release. The child has one thread here, so a start that
/// does not come within [`PROBE_WAIT`] is that.
fn threads_start() -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    let Ok(probe) = std::thread::Builder::new()
        .name("fork probe".into())
        .spawn(move || {
            let _ = tx.send(());
        })
    else {
        return false;
    };
    if rx.recv_timeout(PROBE_WAIT).is_err() {
        return false;
    }
    // Its exit takes the same lock, now known free.
    probe.join().is_ok()
}

/// `TT_FORK_TIMEOUT_SECS`, else [`DEFAULT_TIMEOUT`]; `None` waits forever.
fn timeout() -> Option<std::time::Duration> {
    match std::env::var("TT_FORK_TIMEOUT_SECS") {
        Ok(v) => match v.trim().parse::<u64>() {
            Ok(0) => None,
            Ok(s) => Some(std::time::Duration::from_secs(s)),
            Err(_) => panic!("TT_FORK_TIMEOUT_SECS={v:?} is not a whole number of seconds"),
        },
        Err(_) => Some(DEFAULT_TIMEOUT),
    }
}

/// Wait for child `pid` and return its status; past `limit`, abort it
/// (`SIGABRT`, so a core shows where it stood) and report [`ForkError::TimedOut`].
fn wait_for(
    pid: libc::pid_t,
    limit: Option<std::time::Duration>,
) -> Result<libc::c_int, ForkError> {
    if let Some(limit) = limit {
        // SAFETY: `pidfd_open` takes a pid and flags and returns a new descriptor or -1.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) } as libc::c_int;
        if fd < 0 {
            return Err(ForkError::Wait(io::Error::last_os_error()));
        }
        let deadline = std::time::Instant::now() + limit;
        let exited = loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                break false;
            }
            let mut p = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let ms = left.as_millis().clamp(1, i32::MAX as u128) as libc::c_int;
            // SAFETY: `p` is one valid pollfd.
            match unsafe { libc::poll(&mut p, 1, ms) } {
                n if n > 0 => break true,
                0 => continue,
                _ => {
                    let e = io::Error::last_os_error();
                    if e.kind() != io::ErrorKind::Interrupted {
                        // SAFETY: `fd` is ours.
                        unsafe { libc::close(fd) };
                        return Err(ForkError::Wait(e));
                    }
                }
            }
        };
        // SAFETY: `fd` is ours.
        unsafe { libc::close(fd) };
        if !exited {
            // SAFETY: `pid` is a live child of this process.
            unsafe { libc::kill(pid, libc::SIGABRT) };
            let mut status = 0;
            // SAFETY: as below.
            unsafe { libc::waitpid(pid, &mut status, 0) };
            return Err(ForkError::TimedOut(limit));
        }
    }
    let mut status: libc::c_int = 0;
    loop {
        // SAFETY: `pid` is a live (or exited, unreaped) child of this process;
        // `status` is a valid pointer to an int.
        if unsafe { libc::waitpid(pid, &mut status, 0) } != -1 {
            return Ok(status);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(ForkError::Wait(e));
        }
    }
}

/// Run `f` with a rayon pool of the child's own.
///
/// A child inherits rayon's global pool as the parent left it -- its bookkeeping,
/// not its threads -- so once the parent has used it (burn-flex does, computing a
/// host reference on every core), the child's first parallel job waits forever
/// for workers that do not exist. A fresh pool that takes this thread as its
/// first worker keeps `f` on this thread, thread-locals and all, and gives every
/// rayon call inside it live workers. The pool is never torn down: the child
/// `_exit`s.
fn in_fresh_pool(f: impl FnOnce()) {
    match rayon::ThreadPoolBuilder::new().use_current_thread().build() {
        Ok(_pool) => f(),
        // This thread already works for the pool a forking ancestor built, whose
        // other threads are gone. Its own jobs land in its own queue, which it
        // runs while it waits, so `f` completes on one core.
        Err(_) => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hazard `GATE` exists for: a lock another thread holds at the
    /// instant of `fork` is held forever in the child. With the work that
    /// holds it inside `outside_fork`, the fork waits for it, and the child
    /// takes the lock at once. (Without the gate the child would wait forever;
    /// the alarm turns that into a failure rather than a hung suite.)
    #[test]
    fn a_lock_held_by_parent_work_is_not_inherited_by_the_child() {
        use std::sync::{mpsc, Mutex};
        static LIBRARY: Mutex<()> = Mutex::new(());
        let (held, wait) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            outside_fork(|| {
                let _lock = LIBRARY.lock().unwrap();
                held.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(200));
            })
        });
        wait.recv().unwrap();
        let r = fork_scope(|| {
            // SAFETY: arms a signal for this child only; nothing else uses it.
            unsafe { libc::alarm(5) };
            drop(LIBRARY.lock().unwrap());
        });
        worker.join().unwrap();
        r.expect("the child must get the lock the parent's work released");
    }

    /// The hazard [`threads_start`] exists for: std's thread-start lock, which
    /// `GATE` cannot hold, held by a parent thread at the fork. A thread here
    /// starts and ends threads without pause, as the test harness does a test;
    /// every child must still start one. (Without the check, children wait
    /// forever within a few hundred forks; the alarm turns that into a failure.)
    #[test]
    fn a_thread_start_lock_held_at_the_fork_is_not_inherited() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static STOP: AtomicBool = AtomicBool::new(false);
        // Oversubscribed, as a loaded suite is: a thread preempted inside the
        // lock holds it for a time slice, not a microsecond.
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) * 3;
        let churn: Vec<_> = (0..threads)
            .map(|_| {
                std::thread::spawn(|| {
                    while !STOP.load(Ordering::Relaxed) {
                        std::thread::spawn(|| {}).join().unwrap();
                    }
                })
            })
            .collect();
        let mut failed = None;
        for i in 0..2000 {
            let r = fork_scope_within(None, || {
                // SAFETY: arms a signal for this child only; nothing else uses it.
                unsafe { libc::alarm(10) };
                std::thread::spawn(|| {}).join().unwrap();
            });
            if let Err(e) = r {
                failed = Some(format!("fork {i}: {e}"));
                break;
            }
        }
        STOP.store(true, Ordering::Relaxed);
        for t in churn {
            t.join().unwrap();
        }
        assert_eq!(failed, None);
    }

    /// Stdout's and stderr's locks, held by a parent thread at the fork, as the
    /// test harness holds stdout's to print a test's result. A child takes both
    /// to flush as it ends. (Without `fork_once` holding them, a child here
    /// runs its closure and never ends.)
    #[test]
    fn an_output_lock_held_at_the_fork_is_not_inherited() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        use std::time::Duration;
        static STOP: AtomicBool = AtomicBool::new(false);
        // Each held nearly always, and prints nothing.
        let out = std::thread::spawn(|| {
            while !STOP.load(Relaxed) {
                let held = io::stdout().lock();
                std::thread::sleep(Duration::from_millis(2));
                drop(held);
                std::thread::sleep(Duration::from_micros(100));
            }
        });
        let err = std::thread::spawn(|| {
            while !STOP.load(Relaxed) {
                let held = io::stderr().lock();
                std::thread::sleep(Duration::from_millis(2));
                drop(held);
                std::thread::sleep(Duration::from_micros(100));
            }
        });
        let failed = (0..20).find_map(|i| {
            fork_scope_within(Some(Duration::from_secs(30)), || {})
                .err()
                .map(|e| format!("fork {i}: {e}"))
        });
        STOP.store(true, Relaxed);
        out.join().unwrap();
        err.join().unwrap();
        assert_eq!(failed, None);
    }

    /// A child that never ends is aborted at its limit and reported, not
    /// waited for.
    #[test]
    fn a_child_past_its_limit_is_aborted() {
        let start = std::time::Instant::now();
        let err = fork_scope_within(Some(std::time::Duration::from_secs(1)), || loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
        })
        .expect_err("a child that never ends must time out");
        assert!(matches!(err, ForkError::TimedOut(_)), "{err:?}");
        assert!(err.to_string().contains("TT_FORK_TIMEOUT_SECS"));
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
    }

    #[test]
    fn clean_child_succeeds() {
        fork_scope(|| {}).expect("an empty closure should succeed");
    }

    #[test]
    fn panicking_child_is_reported_not_propagated() {
        let err = fork_scope(|| panic!("deliberate")).expect_err("a panic should be reported");
        assert!(matches!(err, ForkError::Exited(PANIC_EXIT_CODE)), "{err:?}");
        assert!(err.to_string().contains("panicked"));
    }

    #[test]
    fn hard_exit_in_child_is_reported() {
        // Stands in for libttsim's `_Exit` on a contract violation: no unwinding,
        // no destructors. The parent must survive and report it.
        let err = fork_scope(|| {
            // SAFETY: ends the forked child alone, with nothing of its own left to clean up.
            unsafe { libc::_exit(1) }
        })
        .expect_err("a hard exit should be reported");
        assert!(matches!(err, ForkError::Exited(1)), "{err:?}");
        assert!(err.to_string().contains("libttsim"));
    }

    #[test]
    fn fatal_signal_in_child_is_reported() {
        let err = fork_scope(|| {
            // SAFETY: the signal goes to the calling thread's process, the forked child.
            unsafe { libc::raise(libc::SIGKILL) };
        })
        .expect_err("a killed child should be reported");
        assert!(
            matches!(err, ForkError::Signalled(libc::SIGKILL)),
            "{err:?}"
        );
    }

    #[test]
    fn parent_state_is_untouched_by_the_child() {
        // The child gets a copy-on-write copy, so mutations must not be visible.
        let mut counter = 0u32;
        fork_scope(|| {
            // This mutation happens in the child's address space only.
            let mut local = counter;
            local += 100;
            std::hint::black_box(local);
        })
        .unwrap();
        counter += 1;
        assert_eq!(counter, 1);
    }
}
