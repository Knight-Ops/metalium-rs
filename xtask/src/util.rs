//! Small helpers shared by the tasks: paths, hashing, downloads, and formatting generated code.
//!
//! Hashing runs `sha256sum` and downloading runs `curl`, for the few calls that need them (`main.rs`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::cmd;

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
