//! The checks on what shippable crates may depend on: no simulator, no burn-flex, no dev-only feature.

use crate::cmd;
use crate::toml;
use crate::util::workspace_root;

/// What `cargo tree` prints with `args`, from the workspace root.
fn tree(args: &[&str]) -> Result<String, String> {
    let mut cargo = cmd::cargo();
    cargo.arg("tree").args(args).current_dir(workspace_root());
    cmd::text(&mut cargo).map_err(|e| format!("cargo tree {}: {e}", args.join(" ")))
}

/// Flex is a workspace reference backend, never part of burn-tt's dependency graph.
pub fn check_no_flex_in_backend() -> Result<(), String> {
    let tree = tree(&[
        "--offline",
        "--package",
        "burn-tt",
        "--all-features",
        "--edges",
        "normal,build,dev",
        "--prefix",
        "none",
    ])?;
    if tree
        .lines()
        .any(|line| line.split_whitespace().next() == Some("burn-flex"))
    {
        return Err("burn-flex leaked into burn-tt's normal, build, or dev dependencies".into());
    }
    println!("ok: burn-tt has no burn-flex dependency; external references remain allowed");
    Ok(())
}

/// Crates whose dependency tree must stay free of the simulator binding.
pub const SHIPPABLE: &[&str] = &[
    "tt-isa",
    "tt-device",
    "tt-kmd",
    "tt-layout",
    "tt-kernels",
    "tt-firmware-images",
    "burn-tt",
    "tt-mnist",
    "mflashkv",
];

/// Crates that exist only for development, and so are exempt.
///
/// `tt-ttsim` and `tt-ttsim-sys` *are* the binding; `tt-tests` holds the gates that
/// drive it; `xtask` is build tooling.
const DEV_ONLY: &[&str] = &[
    "tt-ttsim",
    "tt-ttsim-sys",
    "tt-tests",
    "burn-tt-conformance",
    "tt-models",
    "tt-serve",
    "tt-dummy",
    "tt-quant",
    "tt-nvme-kv",
    "xtask",
];

/// Every workspace member is classified as shippable or dev-only.
///
/// Without this, [`SHIPPABLE`] is a list someone has to remember to extend, and a
/// new crate would be silently unchecked -- which is the failure mode this whole
/// check exists to prevent, one level up. A new member fails here until it is named.
fn check_every_member_is_classified(root: &std::path::Path) -> Result<(), String> {
    let manifest = std::fs::read_to_string(root.join("Cargo.toml"))
        .map_err(|e| format!("could not read the workspace manifest: {e}"))?;

    let manifest = toml::parse(&manifest).map_err(|e| format!("Cargo.toml: {e}"))?;
    let members: Vec<&str> = manifest
        .entries
        .iter()
        .filter(|e| e.path() == ["workspace", "members"])
        .flat_map(toml::Entry::strings)
        .map(|path| path.rsplit('/').next().unwrap_or(path))
        .collect();

    if members.is_empty() {
        return Err("parsed no workspace members, so this check proves nothing".into());
    }

    let unclassified: Vec<&str> = members
        .iter()
        .copied()
        .filter(|m| !SHIPPABLE.contains(m) && !DEV_ONLY.contains(m))
        .collect();
    if !unclassified.is_empty() {
        return Err(format!(
            "workspace members are neither shippable nor dev-only, so nothing \
             checks them: {}\nAdd each to SHIPPABLE or DEV_ONLY in xtask/src/ship.rs.",
            unclassified.join(", ")
        ));
    }
    Ok(())
}

/// Packages that bind the simulator: never in a shippable crate's tree.
const SIMULATOR: &[&str] = &["tt-ttsim", "tt-ttsim-sys"];

/// Shippable crates that may depend on burn-flex. `tt-mnist` trains on it beside the card (`--host`) and
/// draws its transformer's first weights from it; whether it may ship so is open (`docs/plans/roadmap.md`).
const MAY_USE_FLEX: &[&str] = &["tt-mnist"];

/// Features no shipped build may turn on, and why.
const DEV_FEATURES: &[(&str, &str, &str)] = &[
    (
        "tt-kmd",
        "dev-lock",
        "a shipped build must not refuse a device for a shared lab host's card lock",
    ),
    (
        "tt-firmware-images",
        "ttinsn-experiment",
        "its image is exempt from the build-time instruction gate",
    ),
];

/// What `crate_name` reaches that a shipped crate must not, from `cargo tree`'s lines in the format
/// `<name> <version> ..|<feature>,<feature>`, one package a line, the crate itself among them.
fn leaks(crate_name: &str, tree: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in tree.lines() {
        let (package, features) = line.split_once('|').unwrap_or((line, ""));
        let name = package.split_whitespace().next().unwrap_or_default();
        if SIMULATOR.contains(&name) {
            found.push(format!("{crate_name} depends on {name}"));
        }
        if name == "burn-flex" && !MAY_USE_FLEX.contains(&crate_name) {
            found.push(format!("{crate_name} depends on burn-flex"));
        }
        for (owner, feature, why) in DEV_FEATURES {
            // A package listed again ends its line with ` (*)`.
            let on = features
                .split([',', ' '])
                .any(|enabled| enabled == *feature);
            if name == *owner && on {
                found.push(format!("{crate_name} enables {owner}'s {feature}: {why}"));
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

/// Assert that nothing made for development can reach a shipped artifact.
///
/// `tt-ttsim` binds a third-party `.so`. Binding it for development does not
/// compromise the native-Rust goal; shipping it would. The constraint is only real
/// if something checks, so this is that check. burn-flex, the gates' CPU reference, and
/// the features of [`DEV_FEATURES`] are held to the same rule.
pub fn check_no_sim_in_ship() -> Result<(), String> {
    let mut violations = Vec::new();

    check_every_member_is_classified(&workspace_root())?;

    for crate_name in SHIPPABLE {
        let tree = tree(&[
            "--package",
            crate_name,
            "--edges",
            "normal",
            "--prefix",
            "none",
            "--format",
            "{p}|{f}",
        ])?;
        violations.extend(leaks(crate_name, &tree));
    }

    if violations.is_empty() {
        println!(
            "ok: no shippable crate depends on the simulator binding, on burn-flex (except {}) or on a \
             dev-only feature",
            MAY_USE_FLEX.join(", ")
        );
        Ok(())
    } else {
        Err(format!(
            "a dev-only dependency or feature leaked into a shippable crate:\n  {}",
            violations.join("\n  ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clean_tree_leaks_nothing() {
        let tree = "burn-tt v0.1.0 (/w/crates/burn-tt)|default,fusion,std\n\
                    tt-kmd v0.1.0 (/w/crates/tt-kmd)|\n\
                    tt-firmware-images v0.1.0 (/w/crates/tt-firmware-images)|profile (*)\n";
        assert_eq!(leaks("burn-tt", tree), Vec::<String>::new());
    }

    #[test]
    fn each_prohibition_is_reported() {
        for (line, expected) in [
            ("tt-ttsim v0.1.0 (/w)|", "burn-tt depends on tt-ttsim"),
            (
                "tt-ttsim-sys v0.1.0 (/w)|",
                "burn-tt depends on tt-ttsim-sys",
            ),
            (
                "burn-flex v0.21.0|rayon,std (*)",
                "burn-tt depends on burn-flex",
            ),
            (
                "tt-kmd v0.1.0 (/w)|dev-lock",
                "burn-tt enables tt-kmd's dev-lock",
            ),
            (
                "tt-firmware-images v0.1.0 (/w)|profile,ttinsn-experiment (*)",
                "burn-tt enables tt-firmware-images's ttinsn-experiment",
            ),
        ] {
            let found = leaks("burn-tt", line);
            assert_eq!(found.len(), 1, "{line}: {found:?}");
            assert!(found[0].starts_with(expected), "{line}: {found:?}");
        }
    }

    #[test]
    fn only_the_exempt_crate_may_use_flex() {
        assert!(leaks("tt-mnist", "burn-flex v0.21.0|std").is_empty());
        assert!(!leaks("tt-kernels", "burn-flex v0.21.0|std").is_empty());
    }
}
