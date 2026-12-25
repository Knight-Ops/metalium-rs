//! Locating and pinning the ISA specification tree.
//!
//! The specification is a *pinned input*, exactly like the simulator and
//! `cfg_defines.h`: bumping it invalidates every gate until they are re-run. Until
//! now it was pinned in `PINS.toml` by revision alone, with nothing in the build
//! reading it and nothing checking it. The instruction generator changes that, so
//! the pin has to become enforceable.
//!
//! # Why the content is hashed rather than the tarball
//!
//! The obvious thing to pin is the SHA-256 of
//! `github.com/.../archive/<rev>.tar.gz`. GitHub does not promise those bytes are
//! stable — the archive is regenerated on demand and its gzip framing has changed
//! before — so a tarball hash can fail for a reason that has nothing to do with the
//! specification. Hashing the extracted content instead is stable by construction,
//! and it can say *which file* moved, which is what the standing "re-sync the spec
//! quarterly" task actually needs.

use std::path::{Path, PathBuf};

use crate::util::{sha256_stdin, workspace_root};

/// Where the verified copy lives. Gitignored, like `vendor/cfg_defines.h`.
pub fn vendored_root() -> PathBuf {
    workspace_root().join("vendor").join("tt-isa-documentation")
}

/// Override for working against a checkout of the specification itself.
///
/// Set it to a `tt-isa-documentation` working tree to generate against local
/// edits. It is *not* an escape hatch: the tree still has to match the pinned
/// content digest, so "works on my machine" and "works in CI" cannot diverge.
pub const ROOT_ENV: &str = "TT_ISA_DOCS";

/// The verified specification tree the generators should read.
///
/// Whichever tree is used -- the vendored copy or a local checkout named by
/// [`ROOT_ENV`] -- it is checked against the pinned digest here, so there is one
/// answer to "which specification did this table come from".
pub fn root() -> Result<PathBuf, String> {
    let (root, source) = match std::env::var_os(ROOT_ENV) {
        Some(p) => (PathBuf::from(p), ROOT_ENV),
        None => (vendored_root(), "vendor/tt-isa-documentation"),
    };
    if !root.is_dir() {
        return Err(format!(
            "{} does not exist. Run `cargo xtask fetch-spec`.",
            root.display()
        ));
    }
    let got = digest(&root)?;
    if got != crate::pin::SPEC_CONTENT_SHA256 {
        return Err(format!(
            "{} ({source}) hashes {got}, not the pinned {}.\n\
             It is not the specification revision this table was generated from. \
             Run `cargo xtask fetch-spec --force`, or update PINS.toml and xtask's \
             pin module if the bump is intentional.",
            root.display(),
            crate::pin::SPEC_CONTENT_SHA256
        ));
    }
    Ok(root)
}

/// Directories whose `.md` files the generators and the specification's oracles read,
/// relative to the tree root.
///
/// The first is where every instruction page lives, for all three chips. The two chips' own
/// trees hold redirects to it; they stay in the set so that a page which comes back there is
/// read (and attributed to its chip) and not missed.
const MARKDOWN_ROOTS: &[&str] = &[
    "TensixTile/TensixCoprocessor",
    "BlackholeA0/TensixTile/TensixCoprocessor",
    "WormholeB0/TensixTile/TensixCoprocessor",
];

/// Says what a shared page that names no chip means: see `gen_isa::syntax`.
pub const CONVENTION_PAGE: &str = "TensixTile/README.md";

/// Individual files outside [`MARKDOWN_ROOTS`] that the workspace reads.
///
/// Wormhole's `Atomics.md` carries the `NOC_AT_LEN_BE_*` encodings of both chips, and
/// Blackhole's says that it does. `step117_niu_completion` holds the NIU's register offsets
/// and counter indices to `MemoryMap.md` and `Counters.md`.
///
/// The numerics oracles are among the pages of [`MARKDOWN_ROOTS`]: `crates/tt-tests/build.rs`
/// compiles the C of `VectorUnitMAD.md` and four `SFP*.md`, and `tt_isa::numerics` is
/// differential-tested against it. An oracle that can change underneath the tests without
/// the pin noticing is not an oracle.
const EXTRA_FILES: &[&str] = &[
    CONVENTION_PAGE,
    "BlackholeA0/NoC/Atomics.md",
    "BlackholeA0/NoC/MemoryMap.md",
    "WormholeB0/NoC/Atomics.md",
    "WormholeB0/NoC/Counters.md",
];

/// The machine-readable bit-layout source every encoding diagram is rendered from.
pub const BITS32: &str = "Diagrams/Src/Bits32.py";

/// Every file the workspace reads, sorted, as paths relative to `root`.
///
/// Sorted because the digest is order-sensitive and directory iteration order is
/// not. A missing directory is an error rather than an empty result: silently
/// hashing nothing would make the pin vacuous.
pub fn consumed_files(root: &Path) -> Result<Vec<String>, String> {
    let mut out = vec![BITS32.to_string()];
    for f in EXTRA_FILES {
        out.push((*f).to_string());
    }
    for dir in MARKDOWN_ROOTS {
        let base = root.join(dir);
        if !base.is_dir() {
            return Err(format!(
                "{} is not a directory — is {} really a tt-isa-documentation checkout?",
                base.display(),
                root.display()
            ));
        }
        collect_markdown(&base, dir, &mut out)?;
    }
    for rel in &out {
        let p = root.join(rel);
        if !p.is_file() {
            return Err(format!(
                "{} is missing from the specification tree",
                p.display()
            ));
        }
    }
    out.sort();
    Ok(out)
}

fn collect_markdown(dir: &Path, rel: &str, out: &mut Vec<String>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("reading {}: {e}", dir.display()))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let child_rel = format!("{rel}/{name}");
        let path = entry.path();
        if path.is_dir() {
            collect_markdown(&path, &child_rel, out)?;
        } else if name.ends_with(".md") {
            out.push(child_rel);
        }
    }
    Ok(())
}

/// SHA-256 over every consumed file: for each, its relative path, its length, and
/// its bytes, in sorted path order.
///
/// Lengths are included so that no rearrangement of content between two files can
/// produce the same digest.
pub fn digest(root: &Path) -> Result<String, String> {
    let files = consumed_files(root)?;
    let mut buf: Vec<u8> = Vec::new();
    for rel in &files {
        let contents = std::fs::read(root.join(rel))
            .map_err(|e| format!("reading {}: {e}", root.join(rel).display()))?;
        buf.extend_from_slice(rel.as_bytes());
        buf.push(0);
        buf.extend_from_slice(contents.len().to_string().as_bytes());
        buf.push(0);
        buf.extend_from_slice(&contents);
        buf.push(0);
    }
    sha256_stdin(&buf)
}
