//! Fetching pinned specification inputs into `vendor/`.
//!
//! Everything here is *pinned* and hash-verified on arrival. These are
//! specification inputs, not dependencies: an unnoticed change to one silently
//! changes what the test suite proves, which is why nothing is fetched without a
//! hash to check it against.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::burn_tests;
use crate::cmd;
use crate::pin;
use crate::spec;
use crate::util::{download, download_partial, sha256, workspace_root};

/// Whether `dest` is there and matches its pin, so there is nothing to fetch. One that is there and does not match is an
/// error that ends in `advice`: only `--force` replaces it.
fn matches_pin(
    dest: &Path,
    force: bool,
    digest: impl FnOnce() -> Result<String, String>,
    pinned: &str,
    advice: &str,
) -> Result<bool, String> {
    if force || !dest.exists() {
        return Ok(false);
    }
    let got = digest()?;
    if got != pinned {
        return Err(format!(
            "{} exists but hashes {got}, not the pinned {pinned}.\nRe-run with --force to replace it{advice}",
            dest.display()
        ));
    }
    println!("{} is already present and matches the pin", dest.display());
    Ok(true)
}

/// A file's pin: its SHA-256, and its length where that is pinned too.
#[derive(Clone, Copy)]
struct Pin {
    sha256: &'static str,
    bytes: Option<u64>,
}

impl Pin {
    fn sha256(sha256: &'static str) -> Pin {
        Pin {
            sha256,
            bytes: None,
        }
    }
}

/// Download `url`, which gets the name `dest` only once its bytes match the pin.
fn download_pinned(url: &str, dest: &Path, pin: Pin, max_seconds: u32) -> Result<(), String> {
    let tmp = download_partial(url, dest, max_seconds)?;
    let got = sha256(&tmp)?;
    let len = std::fs::metadata(&tmp)
        .map_err(|e| format!("reading {}: {e}", tmp.display()))?
        .len();
    if got != pin.sha256 || pin.bytes.is_some_and(|bytes| bytes != len) {
        let _ = std::fs::remove_file(&tmp);
        let bytes = pin
            .bytes
            .map_or(String::new(), |b| format!("{b} bytes hashing "));
        return Err(format!(
            "{url} is {len} bytes hashing {got}; the pin is {bytes}{}.\n\
             What is pinned should not change, so the download was corrupted, the file was \
             replaced, or PINS.toml and xtask's pin module disagree.",
            pin.sha256
        ));
    }
    std::fs::rename(&tmp, dest).map_err(|e| format!("renaming into {}: {e}", dest.display()))
}

/// Fetch every pinned simulator build.
///
/// The `.so` files are not committed — each is a few hundred KiB of binary blob
/// with its own release cadence — but they are *pinned*, because they are the
/// oracle every gate is measured against. An unnoticed change to one silently
/// changes what the test suite proves.
pub fn fetch_ttsim(force: bool) -> Result<(), String> {
    for asset in pin::TTSIM_ASSETS {
        let dest = workspace_root().join("vendor").join(asset.filename());
        let there = matches_pin(
            &dest,
            force,
            || sha256(&dest),
            asset.digest(),
            ", or update PINS.toml if the bump is intentional — note that doing so invalidates \
             every gate until they are re-run.",
        )?;
        if there {
            continue;
        }
        let url = format!(
            "https://github.com/tenstorrent/ttsim/releases/download/{}/{}",
            pin::TTSIM_TAG,
            asset.filename()
        );
        download_pinned(&url, &dest, Pin::sha256(asset.digest()), 300)?;
        println!("wrote {} ({})", dest.display(), pin::TTSIM_TAG);
    }
    Ok(())
}

/// Fetch tt-metal's `cfg_defines.h`; [`crate::gen_cfg`] checks it against its pin.
pub fn fetch_cfg_defines(dest: &Path) -> Result<(), String> {
    let url = format!(
        "https://raw.githubusercontent.com/tenstorrent/tt-metal/{}/tt_metal/hw/inc/blackhole/cfg_defines.h",
        pin::TT_METAL_REV
    );
    download(&url, dest, 120)
}

/// A pinned input that is a directory of a repository, fetched as a source tarball and verified by the digest of its
/// content: see [`crate::spec`] for why the tarball's own hash will not do.
struct Tree {
    url: String,
    /// Where it is kept, which also names its tarball and staging directory.
    dest: PathBuf,
    /// What of the tarball is kept, as `tar`'s arguments.
    members: &'static [&'static str],
    digest: fn(&Path) -> Result<String, String>,
    pinned: &'static str,
    /// The revision or tag, for messages.
    version: &'static str,
    /// What a bump of the pin invalidates.
    invalidates: &'static str,
}

impl Tree {
    fn fetch(&self, force: bool) -> Result<(), String> {
        let advice = format!(
            ", or update PINS.toml and xtask's pin module if the bump is intentional — note that \
             doing so invalidates {} until they are re-run.",
            self.invalidates
        );
        let digest = || (self.digest)(&self.dest);
        if matches_pin(&self.dest, force, digest, self.pinned, &advice)? {
            return Ok(());
        }
        let tarball = self.dest.with_extension("tar.gz");
        download(&self.url, &tarball, 300)?;

        // Extract into a staging directory and swap it in, so a failed extraction
        // cannot leave a half-populated tree that the digest check would then have to
        // diagnose.
        let staging = self.dest.with_extension("staging");
        let _ = std::fs::remove_dir_all(&staging);
        std::fs::create_dir_all(&staging)
            .map_err(|e| format!("creating {}: {e}", staging.display()))?;
        let mut tar = Command::new("tar");
        tar.arg("-xzf")
            .arg(&tarball)
            .arg("-C")
            .arg(&staging)
            .args(self.members);
        cmd::run(&mut tar).map_err(|e| format!("extracting {}: {e}", tarball.display()))?;

        let got = (self.digest)(&staging)?;
        if got != self.pinned {
            return Err(format!(
                "content digest mismatch for {}:\n  expected {}\n  got      {got}\n\
                 The pinned version is immutable, so this means either the download was \
                 corrupted or PINS.toml and xtask's pin module disagree about the digest.",
                self.url, self.pinned
            ));
        }
        let _ = std::fs::remove_dir_all(&self.dest);
        std::fs::rename(&staging, &self.dest).map_err(|e| format!("renaming into place: {e}"))?;
        let _ = std::fs::remove_file(&tarball);
        println!("wrote {} ({})", self.dest.display(), self.version);
        Ok(())
    }
}

/// Download and verify the pinned ISA specification tree: the whole repository.
pub fn fetch_spec(force: bool) -> Result<(), String> {
    Tree {
        url: format!(
            "https://github.com/tenstorrent/tt-isa-documentation/archive/{}.tar.gz",
            pin::SPEC_REV
        ),
        dest: spec::vendored_root(),
        // The archive has a single `tt-isa-documentation-<rev>/` top level.
        members: &["--strip-components", "1"],
        digest: spec::digest,
        pinned: pin::SPEC_CONTENT_SHA256,
        version: pin::SPEC_REV,
        invalidates: "every gate",
    }
    .fetch(force)
}

/// Download and verify the pinned Burn backend test suite.
///
/// The tests of `burn-backend-tests`, which is not on crates.io, extracted from
/// the tag's source tarball into `vendor/burn-backend-tests/` and verified by
/// content digest (see [`crate::burn_tests`]). Only `tests/` is kept: it is the
/// only part `burn-tt-conformance` reads.
pub fn fetch_burn_tests(force: bool) -> Result<(), String> {
    Tree {
        url: format!(
            "https://github.com/tracel-ai/burn/archive/refs/tags/{}.tar.gz",
            pin::BURN_TESTS_TAG
        ),
        dest: burn_tests::vendored_root(),
        // The archive's top level is `burn-<version>/`: without three components, the
        // crate's `tests/` is at the root.
        members: &[
            "--strip-components",
            "3",
            "--wildcards",
            "*/crates/burn-backend-tests/tests",
        ],
        digest: |root| burn_tests::digest(&root.join("tests")),
        pinned: pin::BURN_TESTS_CONTENT_SHA256,
        version: pin::BURN_TESTS_TAG,
        invalidates: "the conformance run and its expected-failures list",
    }
    .fetch(force)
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
    let there = matches_pin(
        &dest,
        force,
        || sha256(&dest),
        pin::TTKMD_IOCTL_SHA256,
        ", or update PINS.toml if the bump is intentional — note that bumping this pin without \
         also checking `modinfo tenstorrent` means binding an ABI the loaded driver may not speak.",
    )?;
    if there {
        return Ok(());
    }
    let url = format!(
        "https://raw.githubusercontent.com/tenstorrent/tt-kmd/{}/ioctl.h",
        pin::TTKMD_TAG
    );
    download_pinned(&url, &dest, Pin::sha256(pin::TTKMD_IOCTL_SHA256), 300)?;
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
        if matches_pin(&dest, force, || sha256(&dest), f.sha256, ".")? {
            continue;
        }
        let gz = dir.join(format!("{}.gz", f.name));
        let url = format!("{}/{}.gz", pin::MNIST_URL, f.name);
        download_pinned(&url, &gz, Pin::sha256(f.gz_sha256), 300)?;
        let out = cmd::bytes(Command::new("gzip").arg("-dc").arg(&gz))
            .map_err(|e| format!("decompressing {}: {e}", gz.display()))?;
        let tmp = dest.with_extension("partial");
        std::fs::write(&tmp, &out).map_err(|e| format!("writing {}: {e}", tmp.display()))?;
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
/// The bytes are checked against the pinned length and SHA-256 before they get their final name, so a truncated
/// or substituted file is never mistaken for the pin.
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
            Pin {
                sha256: f.sha256,
                bytes: Some(f.bytes),
            },
            force,
            600.max(u32::try_from(f.bytes / 4_000_000).unwrap_or(u32::MAX)),
        )?;
    }
    if only.is_none_or(|name| name == "images") {
        for f in pin::IMAGE_FILES {
            fetch_pinned(
                f.url,
                &root.join("images").join(f.name),
                Pin {
                    sha256: f.sha256,
                    bytes: Some(f.bytes),
                },
                force,
                120,
            )?;
        }
    }
    Ok(())
}

/// Download `url` to `dest` unless `dest` already matches the pin.
fn fetch_pinned(
    url: &str,
    dest: &Path,
    pin: Pin,
    force: bool,
    max_seconds: u32,
) -> Result<(), String> {
    if matches_pin(dest, force, || sha256(dest), pin.sha256, ".")? {
        return Ok(());
    }
    download_pinned(url, dest, pin, max_seconds)?;
    println!("{} verified", dest.display());
    Ok(())
}
