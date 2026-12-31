//! Small helpers shared by the tasks: paths, hashing, downloads, and formatting generated code.
//!
//! Hashing runs `sha256sum` and downloading runs `curl`, for the few calls that need them (`main.rs`).

use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cmd;

/// `writeln!` for generated source: a `String` takes all that is written to it.
macro_rules! emit {
    ($out:expr, $($line:tt)*) => {{
        use std::fmt::Write as _;
        writeln!($out, $($line)*).expect("a String takes all that is written to it")
    }};
}
pub(crate) use emit;

pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives directly below the workspace root")
        .to_path_buf()
}

pub fn sha256(path: &Path) -> Result<String, String> {
    let out = cmd::text(Command::new("sha256sum").arg(path))
        .map_err(|e| format!("hashing {}: {e}", path.display()))?;
    digest_of(&out)
}

/// SHA-256 of a byte string, for digests that are computed rather than read from
/// a file.
pub fn sha256_stdin(bytes: &[u8]) -> Result<String, String> {
    digest_of(&cmd::filter(&mut Command::new("sha256sum"), bytes)?)
}

/// The digest in what `sha256sum` prints: `<digest>  <file>`.
fn digest_of(printed: &str) -> Result<String, String> {
    printed
        .split_whitespace()
        .next()
        .map(str::to_string)
        .ok_or_else(|| "sha256sum produced no output".to_string())
}

/// Run the generated source through rustfmt.
pub fn rustfmt(source: &str, root: &Path) -> Result<String, String> {
    let mut rustfmt = Command::new("rustfmt");
    rustfmt
        .args(["--edition", "2021", "--emit", "stdout", "--quiet"])
        .current_dir(root);
    cmd::filter(&mut rustfmt, source.as_bytes()).map_err(|e| format!("the generated source: {e}"))
}

/// Seconds since 1970: what a run is named by.
pub fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Download `url` to `dest` in at most `max_seconds`, under another name until it is whole, so that an interrupted fetch cannot leave
/// a truncated file that later hashes as "wrong version".
pub fn download(url: &str, dest: &Path, max_seconds: u32) -> Result<(), String> {
    let tmp = download_partial(url, dest, max_seconds)?;
    std::fs::rename(&tmp, dest).map_err(|e| format!("renaming into {}: {e}", dest.display()))
}

/// Download `url` beside `dest`, for a caller that checks the bytes before it gives them their name.
pub fn download_partial(url: &str, dest: &Path, max_seconds: u32) -> Result<PathBuf, String> {
    println!("fetching {url}");
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    let tmp = dest.with_extension("partial");
    let mut curl = Command::new("curl");
    curl.args(["--fail", "--location", "--silent", "--show-error"])
        .args(["--retry", "4", "--max-time", &max_seconds.to_string()])
        .arg("-o")
        .arg(&tmp)
        .arg(url);
    if let Err(e) = cmd::run(&mut curl) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("downloading {url}: {e}"));
    }
    Ok(tmp)
}

/// Run `f` on each item, `threads` at a time or one a core, starting them in order. The results are in the items' order.
pub fn in_parallel<T: Sync, R: Send>(
    threads: Option<usize>,
    items: &[T],
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let threads = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, NonZero::get))
        .min(items.len());
    let mut done: Vec<(usize, R)> = std::thread::scope(|scope| {
        let work = || {
            let mut done = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(i) else {
                    return done;
                };
                done.push((i, f(item)));
            }
        };
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        workers
            .into_iter()
            .flat_map(|w| match w.join() {
                Ok(done) => done,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::in_parallel;

    #[test]
    fn results_are_in_the_items_order_whoever_ends_first() {
        let items: Vec<u64> = (0..40).collect();
        let slow_first = |&i: &u64| {
            std::thread::sleep(std::time::Duration::from_millis((40 - i) / 4));
            i * 2
        };
        let want: Vec<u64> = items.iter().map(|i| i * 2).collect();
        assert_eq!(in_parallel(Some(7), &items, slow_first), want);
        assert_eq!(in_parallel(None, &items, |i| i * 2), want);
        assert!(in_parallel(None, &[] as &[u64], |i| *i).is_empty());
    }
}
