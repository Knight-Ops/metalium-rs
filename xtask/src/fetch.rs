//! Fetching pinned specification inputs into `vendor/`.
//!
//! Everything here is *pinned* and hash-verified on arrival. These are
//! specification inputs, not dependencies: an unnoticed change to one silently
//! changes what the test suite proves, which is why nothing is fetched without a
//! hash to check it against.

use std::path::Path;
use std::process::Command;

use crate::burn_tests;
use crate::pin;
use crate::spec;
use crate::util::{download, download_within, sha256, workspace_root};

/// Fetch every pinned simulator build.
///
/// The `.so` files are not committed — each is a few hundred KiB of binary blob
/// with its own release cadence — but they are *pinned*, because they are the
/// oracle every gate is measured against. An unnoticed change to one silently
/// changes what the test suite proves.
pub fn fetch_ttsim(force: bool) -> Result<(), String> {
    for asset in pin::TTSIM_ASSETS {
        fetch_ttsim_asset(asset, force)?;
    }
    Ok(())
}

fn fetch_ttsim_asset(asset: &pin::TtsimAsset, force: bool) -> Result<(), String> {
    let dest = workspace_root().join("vendor").join(asset.filename());

    if dest.exists() && !force {
        match sha256(&dest) {
            Ok(h) if h == asset.digest() => {
                println!("{} is already present and matches the pin", dest.display());
                return Ok(());
            }
            Ok(h) => {
                return Err(format!(
                    "{} exists but hashes {h}, not the pinned {}.\n\
                     Re-run with --force to replace it, or update PINS.toml if the bump \
                     is intentional — note that doing so invalidates every gate until \
                     they are re-run.",
                    dest.display(),
                    asset.digest()
                ))
            }
            Err(e) => return Err(e),
        }
    }

    let url = format!(
        "https://github.com/tenstorrent/ttsim/releases/download/{}/{}",
        pin::TTSIM_TAG,
        asset.filename()
    );
    println!("fetching {url}");

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }

    // Download beside the destination, then rename: a failed or interrupted fetch
    // must not leave a truncated .so that later hashes as "wrong version".
    let tmp = dest.with_extension("so.partial");
    let status = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "4",
            "--max-time",
            "300",
            "-o",
        ])
        .arg(&tmp)
        .arg(&url)
        .status()
        .map_err(|e| format!("could not run curl: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("curl failed downloading {url}"));
    }

    let got = sha256(&tmp)?;
    if got != asset.digest() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "hash mismatch for {}:\n  expected {}\n  got      {got}\n\
             The pinned release asset should be immutable, so this means either the \
             download was corrupted or the tag was moved.",
            asset.filename(),
            asset.digest()
        ));
    }

    std::fs::rename(&tmp, &dest).map_err(|e| format!("renaming into place: {e}"))?;
    println!("wrote {} ({})", dest.display(), pin::TTSIM_TAG);
    Ok(())
}

pub fn fetch_cfg_defines(dest: &Path) -> Result<(), String> {
    let url = format!(
        "https://raw.githubusercontent.com/tenstorrent/tt-metal/{}/tt_metal/hw/inc/blackhole/cfg_defines.h",
        pin::TT_METAL_REV
    );
    println!("fetching {url}");
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating {}: {e}", parent.display()))?;
    }
    let tmp = dest.with_extension("h.partial");
    let status = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "4",
            "--max-time",
            "120",
            "-o",
        ])
        .arg(&tmp)
        .arg(&url)
        .status()
        .map_err(|e| format!("could not run curl: {e}"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("curl failed downloading {url}"));
    }
    std::fs::rename(&tmp, dest).map_err(|e| format!("renaming into place: {e}"))
}

/// Download and verify the pinned ISA specification tree.
///
/// Unlike the other two pinned inputs this is a whole repository rather than one
/// file, so it is fetched as a source tarball and verified by content digest —
/// see [`crate::spec`] for why the tarball's own hash will not do.
pub fn fetch_spec(force: bool) -> Result<(), String> {
    let dest = spec::vendored_root();

    if dest.exists() && !force {
        let got = spec::digest(&dest)?;
        if got == pin::SPEC_CONTENT_SHA256 {
            println!("{} is already present and matches the pin", dest.display());
            return Ok(());
        }
        return Err(format!(
            "{} hashes {got}, not the pinned {}.\n\
             Re-run with --force to replace it, or update PINS.toml and xtask's pin \
             module if the bump is intentional — note that doing so invalidates every \
             gate until they are re-run.",
            dest.display(),
            pin::SPEC_CONTENT_SHA256
        ));
    }

    let url = format!(
        "https://github.com/tenstorrent/tt-isa-documentation/archive/{}.tar.gz",
        pin::SPEC_REV
    );
    let tarball = workspace_root()
        .join("vendor")
        .join("tt-isa-documentation.tar.gz");
    download(&url, &tarball)?;

    // Extract into a staging directory and swap it in, so a failed extraction
    // cannot leave a half-populated tree that the digest check would then have to
    // diagnose.
    let staging = workspace_root()
        .join("vendor")
        .join("tt-isa-documentation.staging");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)
        .map_err(|e| format!("creating {}: {e}", staging.display()))?;
    let status = Command::new("tar")
        .args(["-xzf"])
        .arg(&tarball)
        .args(["-C"])
        .arg(&staging)
        // The archive has a single `tt-isa-documentation-<rev>/` top level.
        .args(["--strip-components", "1"])
        .status()
        .map_err(|e| format!("could not run tar: {e}"))?;
    if !status.success() {
        return Err(format!("tar failed extracting {}", tarball.display()));
    }

    let got = spec::digest(&staging)?;
    if got != pin::SPEC_CONTENT_SHA256 {
        return Err(format!(
            "content digest mismatch for the specification tree:\n  \
             expected {}\n  got      {got}\n\
             The pinned revision is immutable, so this means either the download was \
             corrupted or PINS.toml and xtask's pin module disagree about the digest.",
            pin::SPEC_CONTENT_SHA256
        ));
    }

    let _ = std::fs::remove_dir_all(&dest);
    std::fs::rename(&staging, &dest).map_err(|e| format!("renaming into place: {e}"))?;
    let _ = std::fs::remove_file(&tarball);
    println!("wrote {} ({})", dest.display(), pin::SPEC_REV);
    Ok(())
}

/// Download and verify the pinned Burn backend test suite.
///
/// The tests of `burn-backend-tests`, which is not on crates.io, extracted from
/// the tag's source tarball into `vendor/burn-backend-tests/` and verified by
/// content digest (see [`crate::burn_tests`]). Only `tests/` is kept: it is the
/// only part `burn-tt-conformance` reads.
pub fn fetch_burn_tests(force: bool) -> Result<(), String> {
    let dest = burn_tests::vendored_root();
    let tests = dest.join("tests");

    if dest.exists() && !force {
        let got = burn_tests::digest(&tests)?;
        if got == pin::BURN_TESTS_CONTENT_SHA256 {
            println!("{} is already present and matches the pin", dest.display());
            return Ok(());
        }
        return Err(format!(
            "{} hashes {got}, not the pinned {}.\n\
             Re-run with --force to replace it, or update PINS.toml and xtask's pin \
             module if the bump is intentional — note that doing so invalidates the \
             conformance run and its expected-failures list until they are re-run.",
            tests.display(),
            pin::BURN_TESTS_CONTENT_SHA256
        ));
    }

    let url = format!(
        "https://github.com/tracel-ai/burn/archive/refs/tags/{}.tar.gz",
        pin::BURN_TESTS_TAG
    );
    let vendor = workspace_root().join("vendor");
    let tarball = vendor.join("burn-backend-tests.tar.gz");
    download(&url, &tarball)?;

    // Extract into a staging directory and swap it in, for the reason `fetch_spec`
    // does. The archive's top level is `burn-<version>/`; keep only the crate's
    // `tests/` directory, so `--strip-components 3` leaves `tests/` at the root.
    let staging = vendor.join("burn-backend-tests.staging");
    let _ = std::fs::remove_dir_all(&staging);
    std::fs::create_dir_all(&staging)
        .map_err(|e| format!("creating {}: {e}", staging.display()))?;
    let status = Command::new("tar")
        .args(["-xzf"])
        .arg(&tarball)
        .args(["-C"])
        .arg(&staging)
        .args(["--strip-components", "3", "--wildcards"])
        .arg("*/crates/burn-backend-tests/tests")
        .status()
        .map_err(|e| format!("could not run tar: {e}"))?;
    if !status.success() {
        return Err(format!("tar failed extracting {}", tarball.display()));
    }

    let got = burn_tests::digest(&staging.join("tests"))?;
    if got != pin::BURN_TESTS_CONTENT_SHA256 {
        return Err(format!(
            "content digest mismatch for the Burn test suite:\n  \
             expected {}\n  got      {got}\n\
             The pinned tag is immutable, so this means either the download was \
             corrupted or PINS.toml and xtask's pin module disagree about the digest.",
            pin::BURN_TESTS_CONTENT_SHA256
        ));
    }

    let _ = std::fs::remove_dir_all(&dest);
    std::fs::rename(&staging, &dest).map_err(|e| format!("renaming into place: {e}"))?;
    let _ = std::fs::remove_file(&tarball);
    println!("wrote {} ({})", dest.display(), pin::BURN_TESTS_TAG);
    Ok(())
}

/// Fetch the pinned tt-kmd `ioctl.h` into `vendor/`.
///
/// Unlike the specification tree, this header is not something we implement
/// *against* — it is the ABI of a program running on this machine, and the only
/// reason the pin is trustworthy is that the tagged bytes match the DKMS source
/// of the loaded module. Verified on arrival for the usual reason: UMD vendors
/// its own divergent snapshots of this filename, and binding one of those would
/// produce a layout that compiles, runs, and is silently wrong.
pub fn fetch_kmd(force: bool) -> Result<(), String> {
    let dest = workspace_root().join("vendor").join("ioctl.h");

    if dest.exists() && !force {
        match sha256(&dest) {
            Ok(h) if h == pin::TTKMD_IOCTL_SHA256 => {
                println!("{} is already present and matches the pin", dest.display());
                return Ok(());
            }
            Ok(h) => {
                return Err(format!(
                    "{} exists but hashes {h}, not the pinned {}.\n\
                     Re-run with --force to replace it, or update PINS.toml if the bump \
                     is intentional — note that bumping this pin without also checking \
                     `modinfo tenstorrent` means binding an ABI the loaded driver may \
                     not speak.",
                    dest.display(),
                    pin::TTKMD_IOCTL_SHA256
                ))
            }
            Err(e) => return Err(e),
        }
    }

    let url = format!(
        "https://raw.githubusercontent.com/tenstorrent/tt-kmd/{}/ioctl.h",
        pin::TTKMD_TAG
    );
    download(&url, &dest)?;

    let got = sha256(&dest)?;
    if got != pin::TTKMD_IOCTL_SHA256 {
        let _ = std::fs::remove_file(&dest);
        return Err(format!(
            "{url} hashes {got}, not the pinned {}",
            pin::TTKMD_IOCTL_SHA256
        ));
    }
    println!("wrote {} ({})", dest.display(), pin::TTKMD_TAG);
    Ok(())
}

/// Fetch MNIST into `vendor/mnist/`, decompressed, each file checked against
/// both of its pins.
///
/// Data rather than a specification, but pinned for the same reason: the
/// training gate's loss curve is a function of it, and a silently different
/// dataset would move the curve without any code changing.
pub fn fetch_mnist(force: bool) -> Result<(), String> {
    let dir = workspace_root().join("vendor").join("mnist");
    std::fs::create_dir_all(&dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    for f in pin::MNIST_FILES {
        let dest = dir.join(f.name);
        if dest.exists() && !force {
            let h = sha256(&dest)?;
            if h == f.sha256 {
                println!("{} is already present and matches the pin", dest.display());
                continue;
            }
            return Err(format!(
                "{} exists but hashes {h}, not the pinned {}. Re-run with --force.",
                dest.display(),
                f.sha256
            ));
        }
        let gz = dir.join(format!("{}.gz", f.name));
        let url = format!("{}/{}.gz", pin::MNIST_URL, f.name);
        download(&url, &gz)?;
        let h = sha256(&gz)?;
        if h != f.gz_sha256 {
            let _ = std::fs::remove_file(&gz);
            return Err(format!("{url} hashes {h}, not the pinned {}", f.gz_sha256));
        }
        let out = Command::new("gzip")
            .arg("-dc")
            .arg(&gz)
            .output()
            .map_err(|e| format!("could not run gzip: {e}"))?;
        if !out.status.success() {
            return Err(format!("gzip could not decompress {}", gz.display()));
        }
        let tmp = dest.with_extension("partial");
        std::fs::write(&tmp, &out.stdout).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
        let h = sha256(&tmp)?;
        if h != f.sha256 {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "{} decompresses to a file hashing {h}, not the pinned {}",
                f.name, f.sha256
            ));
        }
        std::fs::rename(&tmp, &dest)
            .map_err(|e| format!("renaming into {}: {e}", dest.display()))?;
        let _ = std::fs::remove_file(&gz);
        println!("{} verified", dest.display());
    }
    Ok(())
}

/// The model ladder's pinned inputs under `vendor/weights/`: each model's weights (name them
/// with `only`) and the test images (`only = "images"`). `None` fetches everything.
///
/// The bytes are checked against the pinned length and SHA-256 before they are left under their
/// final name, so a truncated or substituted file is never mistaken for the pin.
pub fn fetch_weights(only: Option<&str>, force: bool) -> Result<(), String> {
    if let Some(name) = only {
        if name != "images" && !pin::WEIGHT_FILES.iter().any(|f| f.model == name) {
            let known: Vec<&str> = pin::WEIGHT_FILES
                .iter()
                .map(|f| f.model)
                .chain(["images"])
                .collect();
            return Err(format!(
                "no pinned weights named `{name}`; known: {}",
                known.join(", ")
            ));
        }
    }
    let root = workspace_root().join("vendor").join("weights");
    for f in pin::WEIGHT_FILES.iter().filter(|f| match only {
        Some(name) => f.model == name,
        None => !f.on_request,
    }) {
        let url = format!(
            "{}/{}/resolve/{}/{}",
            pin::WEIGHTS_URL,
            f.repo,
            f.revision,
            f.file
        );
        // Ten minutes, or as long as the file takes at 4 MB/s (SmolLM2-1.7B's 3.4 GB: 14 minutes).
        fetch_pinned(
            &url,
            &root.join(f.model).join(f.file),
            f.bytes,
            f.sha256,
            force,
            600.max(u32::try_from(f.bytes / 4_000_000).unwrap_or(u32::MAX)),
        )?;
    }
    if only.is_none_or(|name| name == "images") {
        for f in pin::IMAGE_FILES {
            fetch_pinned(
                f.url,
                &root.join("images").join(f.name),
                f.bytes,
                f.sha256,
                force,
                120,
            )?;
        }
    }
    Ok(())
}

/// Download `url` to `dest` unless `dest` already matches the pin, and verify it either way.
fn fetch_pinned(
    url: &str,
    dest: &Path,
    bytes: u64,
    sha: &str,
    force: bool,
    seconds: u32,
) -> Result<(), String> {
    if dest.exists() && !force {
        let h = sha256(dest)?;
        if h == sha {
            println!("{} is already present and matches the pin", dest.display());
            return Ok(());
        }
        return Err(format!(
            "{} exists but hashes {h}, not the pinned {sha}. Re-run with --force.",
            dest.display()
        ));
    }
    download_within(url, dest, seconds)?;
    let len = std::fs::metadata(dest)
        .map_err(|e| format!("reading {}: {e}", dest.display()))?
        .len();
    let h = sha256(dest)?;
    if len != bytes || h != sha {
        let _ = std::fs::remove_file(dest);
        return Err(format!(
            "{url} is {len} bytes hashing {h}; the pin is {bytes} bytes hashing {sha}"
        ));
    }
    println!("{} verified", dest.display());
    Ok(())
}
