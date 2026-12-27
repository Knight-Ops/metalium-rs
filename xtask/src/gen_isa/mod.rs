//! `Diagrams/Src/Bits32.py` -> `tt_isa::isa`.
//!
//! The Tensix instruction set is described twice in the specification, in two
//! notations written for two different readers:
//!
//! * `Diagrams/Src/Bits32.py` — a drawing script. Each entry places labelled
//!   rectangles over a word, and the rectangles are the bit fields.
//! * Each instruction page's `## Syntax` block — a hand-written C macro call
//!   template, `TT_PACR(/* u2 */ CfgContext, …)`, for a human to copy.
//!
//! Neither is generated from the other. They are produced by different tooling for
//! different purposes, so a slip in one does not propagate to the other. **That is
//! what makes checking them against each other worth anything**, and it is the
//! standard this repository already applies elsewhere: `gen-cfg` checks a
//! machine-generated header against the prose that documents it.
//!
//! The weakness is worth stating plainly: same repository, same revision, often the
//! same author. A shared *misunderstanding* survives both sources, and only silicon
//! settles that. What this catches is transcription error, which is the failure mode
//! that actually bites when a human copies 818 bit positions.

pub mod bits32;
pub mod check;
pub mod measured;
pub mod model;
pub mod provenance;
pub mod render;
pub mod syntax;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use crate::spec;

/// Everything the generator needs, parsed and checked.
pub struct Sources {
    pub diagrams: Vec<model::Diagram>,
    pub provenance: BTreeMap<String, (provenance::Provenance, String)>,
    /// Diagram key -> the `TT_*` macro name its page documents.
    pub mnemonics: BTreeMap<String, String>,
    /// Diagram key -> every macro name on its page.
    ///
    /// Almost always one. `RMWCIB` has four, `TT_RMWCIB0` through `TT_RMWCIB3`,
    /// because the digit is part of its opcode.
    pub variants: BTreeMap<String, Vec<String>>,
    /// Documented key -> the gates that measured it on Blackhole first.
    pub corroborated: BTreeMap<String, String>,
    pub report: Report,
}

/// What the checks found, for `check-isa-sources` to print.
pub struct Report {
    pub instructions: usize,
    pub layouts: usize,
    pub fields: usize,
    pub complete: usize,
    pub pages: usize,
    pub pairs: usize,
    pub unchecked: Vec<String>,
    pub provenance_counts: BTreeMap<&'static str, usize>,
    pub corroborated: usize,
    /// Diagrams of a chip this workspace does not run on.
    pub elsewhere: Vec<String>,
}

/// Read the pinned specification, parse both descriptions of the instruction set,
/// and check them against each other.
///
/// Shared by `check-isa-sources` and `gen-isa`, so that generating cannot happen
/// against sources the checks would have rejected.
pub fn load() -> Result<Sources, String> {
    let root = spec::root()?;
    let source = std::fs::read_to_string(root.join(spec::BITS32))
        .map_err(|e| format!("reading {}: {e}", root.join(spec::BITS32).display()))?;

    let unused = bits32::unused(&source);
    if !unused.is_empty() {
        return Err(format!(
            "SPECIAL_LABELS has entries nothing uses: {}.\n\
             An exception that is no longer needed means the specification changed \
             shape somewhere nobody looked. Remove it deliberately.",
            unused.join(", ")
        ));
    }

    let diagrams = bits32::parse(&source)?;
    let diagrams = check::dedupe(diagrams)?;
    check::structure(&diagrams)?;

    // What a page that names no chip means is the specification's to say.
    let convention = std::fs::read_to_string(root.join(spec::CONVENTION_PAGE))
        .map_err(|e| format!("reading {}: {e}", spec::CONVENTION_PAGE))?;
    if !convention
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .contains(syntax::CONVENTION)
    {
        return Err(format!(
            "{} no longer says \"{}\", which is what attributes an encoding to a chip",
            spec::CONVENTION_PAGE,
            syntax::CONVENTION
        ));
    }

    let mut pages = Vec::new();
    for rel in spec::consumed_files(&root)? {
        if !rel.ends_with(".md") {
            continue;
        }
        let text =
            std::fs::read_to_string(root.join(&rel)).map_err(|e| format!("reading {rel}: {e}"))?;
        pages.extend(syntax::parse_page(&rel, &text, describes(&root, &rel)?)?);
    }

    let crossed = check::cross_check(&diagrams, &pages)?;

    let stale = check::stale_exceptions(&crossed);
    if !stale.is_empty() {
        return Err(format!(
            "these exceptions are no longer needed: {}.\n\
             Remove them deliberately — an exception that stopped applying means the \
             specification moved somewhere nobody looked.",
            stale.join(", ")
        ));
    }

    if !crossed.unembedded.is_empty() {
        return Err(format!(
            "Bits32.py defines diagrams no page embeds: {}.\n\
             The page is what says which chip the encoding applies to, so a diagram \
             without one has no provenance.",
            crossed.unembedded.join(", ")
        ));
    }

    // Quasar's own encodings stop here. They share opcodes with this chip's (`0x99` is
    // `SFPARECIP` on one and `SFPNONLINEAR` on the other), so they must not reach a table
    // that says what a word means.
    let mut provenance = provenance::classify(&pages)?;
    let (mut diagrams, elsewhere): (Vec<_>, Vec<_>) = diagrams
        .into_iter()
        .partition(|d| provenance.contains_key(&d.key));

    // Two independent ways of asking "is this an instruction?" -- does the diagram
    // carry an opcode at bits 24..31, and does its page document a macro call --
    // and they must give the same answer. Neither is derived from the other, so
    // this is free evidence that the split between instructions and the `Src`/`Dst`
    // datum layouts is real rather than a naming convention.
    let no_opcode: BTreeSet<&str> = diagrams
        .iter()
        .filter(|d| d.opcode_field().is_none())
        .map(|d| d.key.as_str())
        .collect();
    let no_macro: BTreeSet<&str> = crossed.unchecked.iter().map(String::as_str).collect();
    if no_opcode != no_macro {
        return Err(format!(
            "`has an opcode` and `has a macro` disagree about which diagrams are \
             instructions.\n  opcode but no macro: {:?}\n  macro but no opcode: {:?}",
            no_opcode.difference(&no_macro).collect::<Vec<_>>(),
            no_macro.difference(&no_opcode).collect::<Vec<_>>(),
        ));
    }

    let mut mnemonics = BTreeMap::new();
    let mut variants: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (key, names) in &crossed.names {
        mnemonics.insert(key.clone(), names[0].clone());
        // One diagram and several macros document several encodings of it. Only `RMWCIB`
        // does this, and the check in `render` insists on that.
        if names.len() > 1 {
            variants.insert(key.clone(), names.clone());
        }
    }

    // Measured Blackhole layouts join last, after the specification has been
    // checked on its own terms: they are not part of it, and must not be able to
    // mask a disagreement inside it. They then face the same structural checks.
    let root = crate::util::workspace_root();
    measured::apply(
        measured::SOURCE,
        measured::MEASURED,
        &measured::gate_exists(&root),
        &pages,
        &mut diagrams,
        &mut provenance,
        &mut mnemonics,
    )?;
    let corroborated = measured::corroborate(
        measured::CORROBORATED,
        &measured::gate_exists(&root),
        &diagrams,
        &provenance,
    )?;
    check::structure(&diagrams)?;

    let mut provenance_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (p, _) in provenance.values() {
        *provenance_counts.entry(p.variant_name()).or_default() += 1;
    }

    let instructions = diagrams
        .iter()
        .filter(|d| d.opcode_field().is_some())
        .count();
    let report = Report {
        instructions,
        layouts: diagrams.len() - instructions,
        fields: diagrams.iter().map(|d| d.fields.len()).sum(),
        // Reported because it is the surprising number: the diagrams label only the
        // bits that carry meaning, so most of them leave gaps. Anything that assumed
        // a diagram partitioned its word would be wrong about nearly all of them.
        complete: diagrams.iter().filter(|d| d.undrawn() == 0).count(),
        pages: pages.len(),
        pairs: crossed.pairs,
        unchecked: crossed.unchecked.clone(),
        provenance_counts,
        corroborated: corroborated.len(),
        elsewhere: elsewhere.into_iter().map(|d| d.key).collect(),
    };

    Ok(Sources {
        diagrams,
        provenance,
        mnemonics,
        variants,
        corroborated,
        report,
    })
}

/// The chips a page is about when it says nothing, from where it is in the tree.
///
/// A page of the shared tree is about all three ([`syntax::CONVENTION`]). One of a chip's own
/// tree is about that chip, and about the other if the page of the same name there says it is
/// shared: `BlackholeA0/NoC/Atomics.md` is three lines that point at Wormhole's.
fn describes(root: &std::path::Path, rel: &str) -> Result<syntax::Chips, String> {
    use syntax::Chips;
    let (rest, own, other, other_tree) = if let Some(r) = rel.strip_prefix("WormholeB0/") {
        (r, Chips::WORMHOLE, Chips::BLACKHOLE, "BlackholeA0")
    } else if let Some(r) = rel.strip_prefix("BlackholeA0/") {
        (r, Chips::BLACKHOLE, Chips::WORMHOLE, "WormholeB0")
    } else {
        return Ok(Chips::ALL);
    };
    let name = if own == Chips::WORMHOLE {
        "Wormhole"
    } else {
        "Blackhole"
    };
    let twin = root.join(other_tree).join(rest);
    let shared = std::fs::read_to_string(&twin)
        .map(|t| t.contains(&format!("This document is shared with the {name} tree")))
        .unwrap_or(false);
    Ok(if shared { own.with(other) } else { own })
}

/// Parse and cross-check the specification sources without generating anything.
///
/// Split out from generation deliberately: it is the step where the two descriptions
/// of the instruction set are compared, and it is useful on its own after a
/// specification re-sync.
pub fn check_sources() -> Result<(), String> {
    let r = load()?.report;
    println!(
        "ok: {} diagrams ({} with an opcode, {} layouts), {} fields, {} covering every bit of their word",
        r.instructions + r.layouts,
        r.instructions,
        r.layouts,
        r.fields,
        r.complete,
    );
    println!(
        "ok: {} pages, {} (diagram, macro, chip) comparisons agree on names, widths, signedness and slot positions; \
         {} diagram(s) have no syntax block to check against: {}",
        r.pages,
        r.pairs,
        r.unchecked.len(),
        r.unchecked.join(", "),
    );
    println!(
        "ok: provenance {:?}; {} documented layouts agree with what gates measured first",
        r.provenance_counts, r.corroborated
    );
    println!(
        "ok: {} diagrams are of another chip alone and left out: {}",
        r.elsewhere.len(),
        r.elsewhere.join(", ")
    );
    Ok(())
}

/// Regenerate `crates/tt-isa/src/isa/generated.rs`.
///
/// Committed rather than produced by a build script, for the same reasons as the
/// configuration table next door: it keeps `tt-isa` free of build dependencies and
/// buildable for `riscv32im` with nothing but rustc, it makes 145 encodings
/// reviewable, and it turns a specification bump into a diff someone can read.
pub fn generate(check_only: bool) -> Result<(), String> {
    let sources = load()?;
    let rendered = render::render(&render::Input {
        diagrams: &sources.diagrams,
        provenance: &sources.provenance,
        mnemonics: &sources.mnemonics,
        variants: &sources.variants,
        corroborated: &sources.corroborated,
        spec_rev: crate::pin::SPEC_REV,
    })?;
    let root = crate::util::workspace_root();
    let generated = crate::util::rustfmt(&rendered, &root)?;
    let dest = root.join("crates/tt-isa/src/isa/generated.rs");

    if check_only {
        let current = std::fs::read_to_string(&dest)
            .map_err(|e| format!("reading {}: {e}", dest.display()))?;
        if current == generated {
            println!(
                "ok: {} is up to date with the pinned specification",
                dest.display()
            );
            Ok(())
        } else {
            Err(format!(
                "{} is out of date with the pinned Bits32.py.\n\
                 Run `cargo xtask gen-isa` and commit the result.",
                dest.display()
            ))
        }
    } else {
        std::fs::write(&dest, &generated)
            .map_err(|e| format!("writing {}: {e}", dest.display()))?;
        println!("wrote {} ({} bytes)", dest.display(), generated.len());
        Ok(())
    }
}
