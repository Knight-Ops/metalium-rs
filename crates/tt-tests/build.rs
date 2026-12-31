//! Compiles the specification's own models for the differential tests.
//!
//! The device firmware used to be built here too; it is now built by
//! `tt-firmware-images`, which ships, and which this crate re-exports.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The C functions of the Vector Unit's pages that `tt_isa::numerics` ports, extracted
/// from the pinned tree: `(page, a line the block holds)`.
///
/// The tolerance policy is "never a guessed epsilon": the device gates assert results
/// against the ports bit for bit, so each port is held to the page's own C and not to a
/// copy of its answers. A slip in a lookup table or a shift cannot hide.
const MODELS: &[(&str, &str)] = &[
    ("SFPARECIP.md", "uint32_t ApproxRecip("),
    ("SFPLE.md", "bool SignMagIsSmaller("),
    ("SFPLUT.md", "uint32_t Lut8ToFp32("),
    ("SFPLUTFP32.md", "uint32_t Lut16ToFp32("),
    ("VectorUnitMAD.md", "uint32_t MAD("),
];

/// What the pages' pseudocode takes as given (`Glossary.md`): `TTArchitecture`, and
/// unsigned integers of any width, which hold their value modulo `2^N` and promote as C's
/// do. The constructor is explicit, so that `?:` between one of them and an integer has a
/// single common type.
const PRELUDE: &str = r#"
#include <bit>
#include <cstdint>
#include <type_traits>

enum Architecture { Wormhole, Blackhole, Quasar };
static thread_local Architecture TTArchitecture = Blackhole;

template <unsigned N> struct Uint {
  using Wide = std::conditional_t<(N > 32), uint64_t, uint32_t>;
  static constexpr Wide MASK = Wide(~uint64_t(0) >> (64 - N));
  Wide v;
  Uint() : v(0) {}
  template <class T> explicit Uint(T x) : v(Wide(x) & MASK) {}
  template <class T> Uint &operator=(T x) { v = Wide(x) & MASK; return *this; }
  template <class T> Uint &operator|=(T x) { v = (v | Wide(x)) & MASK; return *this; }
  operator Wide() const { return v; }
};

static inline uint32_t bits(uint64_t x, unsigned hi, unsigned lo) {
  return uint32_t((x >> lo) & (~uint64_t(0) >> (63 - (hi - lo))));
}
"#;

/// The entry point of `MAD` for each architecture: Blackhole's is what is ported, and
/// Wormhole's shows that the port is not simply any multiply-add.
const ENTRIES: &str = r#"
uint32_t mad_blackhole(uint32_t a, uint32_t b, uint32_t c) {
  TTArchitecture = Blackhole;
  return MAD(a, b, c, false);
}
uint32_t mad_wormhole(uint32_t a, uint32_t b, uint32_t c) {
  TTArchitecture = Wormhole;
  return MAD(a, b, c, false);
}
"#;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(have_spec_models)");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("Cargo sets it"));
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("Cargo sets it"));
    let pages = manifest.join("../../vendor/tt-isa-documentation/TensixTile/TensixCoprocessor");
    build_models(&out_dir, &pages);
}

/// Extract and compile [`MODELS`] into `libspecmodels.a`, for `fma_oracle` and
/// `sfpu_models_oracle`. Skipped without the tree (`cargo xtask fetch-spec`), and with a
/// warning without a C++ compiler: a missing compiler is an environment gap, not a finding
/// about a port.
///
/// Shelled out to `c++` for the same reason `xtask` shells out to `curl`: a
/// build-dependency would be a larger commitment than the job needs.
fn build_models(out_dir: &Path, pages: &Path) {
    let mut c = format!("{PRELUDE}\nextern \"C\" {{\n");
    for (page, marker) in MODELS {
        let path = pages.join(page);
        println!("cargo:rerun-if-changed={}", path.display());
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let block = text
            .split("```c")
            .skip(1)
            .map(|b| b.split("```").next().unwrap_or(""))
            .find(|b| b.contains(marker))
            .unwrap_or_else(|| panic!("{page}: no C block holds `{marker}`"));
        let block = translate(block).unwrap_or_else(|why| panic!("{page}: {why}"));
        c += &format!("/* {page} */\n{block}\n");
    }
    c += ENTRIES;
    c += "}\n";
    let src = out_dir.join("spec_models.cc");
    std::fs::write(&src, c).expect("OUT_DIR takes a file");
    let obj = out_dir.join("spec_models.o");
    let lib = out_dir.join("libspecmodels.a");
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "c++".into());
    let Ok(status) = Command::new(&cxx)
        .args(["-std=c++20", "-fno-exceptions", "-c", "-O2", "-fPIC", "-o"])
        .arg(&obj)
        .arg(&src)
        .status()
    else {
        println!("cargo:warning=no C++ compiler found; the specification's models are not tested");
        return;
    };
    assert!(
        status.success(),
        "compiling the pages' models failed: {}",
        src.display()
    );
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".into());
    let Ok(status) = Command::new(&ar).arg("crs").arg(&lib).arg(&obj).status() else {
        println!("cargo:warning=no `ar` found; the specification's models are not tested");
        return;
    };
    assert!(status.success(), "archiving the models failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-cfg=have_spec_models");
}

/// Rewrite the three things the pages write that C++ does not have: `x.Bits[hi:lo]`,
/// `x.Bit[n]`, and a declaration of a `uintN_t` that is no C type. Nothing else changes, so
/// anything new fails to compile.
fn translate(block: &str) -> Result<String, String> {
    let mut out = String::new();
    for line in block.lines() {
        out += &declare(&bit_reads(line)?);
        out.push('\n');
    }
    Ok(out)
}

fn bit_reads(line: &str) -> Result<String, String> {
    let mut line = line.to_string();
    while let Some(at) = line.find(".Bit") {
        let bad = || format!("a bit field read in a form not known: `{}`", line.trim());
        let rest = &line[at..];
        let ranged = rest.starts_with(".Bits[");
        let open = at + rest.find('[').ok_or_else(bad)?;
        if &line[at..open] != if ranged { ".Bits" } else { ".Bit" } {
            return Err(bad());
        }
        let close = open + line[open..].find(']').ok_or_else(bad)?;
        let start = line[..at]
            .rfind(|c: char| !(c.is_alphanumeric() || c == '_'))
            .map_or(0, |i| i + 1);
        let (name, index) = (&line[start..at], &line[open + 1..close]);
        if name.is_empty() {
            return Err(bad());
        }
        let (hi, lo) = if ranged {
            index.split_once(':').ok_or_else(bad)?
        } else {
            (index, index)
        };
        line = format!(
            "{}bits({name}, ({hi}), ({lo})){}",
            &line[..start],
            &line[close + 1..]
        );
    }
    Ok(line)
}

/// `uint25_t Rounded = 0;` -> `Uint<25> Rounded(0);`
fn declare(line: &str) -> String {
    let code = line.trim_start();
    let indent = &line[..line.len() - code.len()];
    let parts = code
        .strip_prefix("uint")
        .and_then(|r| r.split_once("_t "))
        .and_then(|(n, rest)| Some((n.parse::<u32>().ok()?, rest)));
    match parts {
        Some((n, rest)) if ![8, 16, 32, 64].contains(&n) => {
            let decl = match rest.strip_suffix(';').and_then(|r| r.split_once(" = ")) {
                Some((name, value)) => format!("{name}({value});"),
                None => rest.to_string(),
            };
            format!("{indent}Uint<{n}> {decl}")
        }
        _ => line.to_string(),
    }
}
