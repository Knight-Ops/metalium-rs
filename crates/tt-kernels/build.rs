//! The source identity of the code that builds a product's programs and lists (this crate's and
//! `tt-isa`'s sources), for the caches a process keeps for the next one (`crate::cache`): a
//! choice measured by one build is never read by another, whose programs or candidates may
//! differ without the firmware images changing. FNV-1a over each file's path (relative to its
//! crate) and bytes, in path order; `TT_KERNELS_SOURCE`.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let roots = [here.join("src"), here.join("../tt-isa/src")];
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for (i, root) in roots.iter().enumerate() {
        println!("cargo:rerun-if-changed={}", root.display());
        let mut all = Vec::new();
        files(root, &mut all);
        all.sort();
        for f in all {
            let rel = f.strip_prefix(root).unwrap_or(&f);
            eat(format!("{i}:{}", rel.display()).as_bytes());
            eat(&std::fs::read(&f).unwrap_or_default());
        }
    }
    println!("cargo:rustc-env=TT_KERNELS_SOURCE={h:016x}");
}
