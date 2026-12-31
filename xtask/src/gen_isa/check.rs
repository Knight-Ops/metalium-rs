//! Invariants every parsed diagram must satisfy.
//!
//! These need no second source to be worth running: they catch parser bugs and
//! upstream changes that are syntactically fine but semantically new. Each one is
//! exercised by a mutation test in [`super::tests`] — an invariant nobody has
//! watched reject something is not yet evidence.

use std::collections::{BTreeMap, BTreeSet};

use super::model::{Diagram, DrawnField, Label};
use super::syntax::{self, Chips, Embedded, MacroCall, Page, Term};

/// Collapse keys defined more than once, insisting the definitions agree.
///
/// Python silently keeps the last of two equal keys. Doing the same would hide the day
/// two copies diverge, so this compares them and keeps one.
pub fn dedupe(diagrams: Vec<Diagram>) -> Result<Vec<Diagram>, String> {
    let mut seen: BTreeMap<String, Diagram> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();

    for d in diagrams {
        match seen.get(&d.key) {
            None => {
                order.push(d.key.clone());
                seen.insert(d.key.clone(), d);
            }
            Some(first) => {
                // Compared on content, not on `DrawnField::line`: the two copies
                // are at different lines by definition, and that is not a
                // disagreement about the encoding.
                let same = |a: &Diagram, b: &Diagram| {
                    a.nbits == b.nbits
                        && a.fields.len() == b.fields.len()
                        && a.fields.iter().zip(&b.fields).all(|(x, y)| {
                            x.first_bit == y.first_bit && x.width == y.width && x.label == y.label
                        })
                };
                if !same(first, &d) {
                    return Err(format!(
                        "`{}` is defined twice, at lines {} and {}, and the two \
                         definitions differ. Python keeps the last silently; decide \
                         which is right rather than inheriting that.",
                        d.key, first.line, d.line
                    ));
                }
            }
        }
    }

    Ok(order
        .into_iter()
        .map(|k| seen.remove(&k).unwrap())
        .collect())
}

/// Per-diagram structural invariants.
pub fn structure(diagrams: &[Diagram]) -> Result<(), String> {
    let mut computed: Vec<&str> = Vec::new();

    for d in diagrams {
        for (i, f) in d.fields.iter().enumerate() {
            if f.last_bit() >= u32::from(d.nbits) {
                return Err(format!(
                    "line {}: `{}` field at bits {}..={} runs past the {}-bit word",
                    f.line,
                    d.key,
                    f.first_bit,
                    f.last_bit(),
                    d.nbits
                ));
            }
            for g in &d.fields[i + 1..] {
                if f.mask() & g.mask() != 0 {
                    return Err(format!(
                        "line {}: `{}` fields at bits {}..={} and {}..={} overlap",
                        f.line,
                        d.key,
                        f.first_bit,
                        f.last_bit(),
                        g.first_bit,
                        g.last_bit()
                    ));
                }
            }
            if let Label::Fixed { value } = &f.label {
                let max = if f.width >= 32 {
                    u32::MAX
                } else {
                    (1u32 << f.width) - 1
                };
                if *value > max {
                    return Err(format!(
                        "line {}: `{}` fixed value {value:#x} does not fit the {}-bit \
                         field at bit {}",
                        f.line, d.key, f.width, f.first_bit
                    ));
                }
            }
            if matches!(f.label, Label::Computed { .. }) {
                computed.push(&d.key);
            }
        }
    }

    // `RMWCIB`'s `0xB3 + Index1` is the only opcode in the instruction set that
    // carries an operand. A second one would need its own decision about how to
    // split the opcode from the field, so it stops the build rather than being
    // handled by a rule invented for one case.
    match computed.as_slice() {
        ["RMWCIB"] => Ok(()),
        [] => Err("`RMWCIB`'s computed opcode has disappeared from Bits32.py".into()),
        other => Err(format!(
            "expected exactly one computed opcode (`RMWCIB`), found {}: {}",
            other.len(),
            other.join(", ")
        )),
    }
}

/// Diagram fields the documented macro form does not expose.
///
/// A macro that takes fewer operands than the diagram draws is not a
/// disagreement: it is the documented calling convention pinning a field. `ZEROACC`
/// draws `Revert`, but `TT_ZEROACC` does not offer it; the six ADC instructions all
/// draw `ThreadOverride`, which ttsim reports as unsupported anyway.
///
/// Each row is `(diagram key, field name, why)`. Kept as data rather than a rule so
/// that a *new* omission is a finding: the specification growing a pinned field is
/// something to notice, not something to absorb.
const PINNED_BY_MACRO: &[(&str, &str, &str)] = &[
    (
        "SFPLUTFP32_BH",
        "Mod1Mirror",
        "a copy of Mod1 the macro fills in",
    ),
    ("ZEROACC", "Revert", "not offered by TT_ZEROACC"),
    ("ATSWAP", "SingleDataReg", "not offered by TT_ATSWAP"),
    (
        "SETADCXY",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
    (
        "SETADCZW",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
    (
        "INCADCXY",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
    (
        "INCADCZW",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
    (
        "ADDRCRXY",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
    (
        "ADDRCRZW",
        "ThreadOverride",
        "not offered; ttsim reports it unsupported",
    ),
];

/// Operands a syntax block takes that a diagram beside it does not draw.
///
/// One block often stands for several forms of an instruction, or for the same one on two
/// chips. Each row is `(diagram key, operand name, why)`.
const NOT_DRAWN: &[(&str, &str, &str)] = &[
    (
        "SETRWC",
        "Sp",
        "Blackhole only, bit 4: the page gives it in words (\"On Blackhole, bit 4 of the last \
         operand, `Sp`, is also meaningful\") and in a comment of the block",
    ),
    ("SFPPUSHC", "Mod1", "0 on Wormhole; `SFPPUSHC_BH` draws it"),
    (
        "SFPSTOCHRND",
        "Imm5",
        "read only by `Mod1` 4 and 5, the `i` form",
    ),
    ("SFPSTOCHRND", "UseImm5", "as `Imm5`"),
    (
        "SFPSTOCHRND",
        "VB",
        "not read on Wormhole outside the `i` form",
    ),
    (
        "SFPSTOCHRND_BH",
        "Imm5",
        "read only by `Mod1` 4 and 5, the `i` form",
    ),
    ("SFPSTOCHRND_BH", "UseImm5", "as `Imm5`"),
];

/// Widths that differ between a diagram and its syntax block by the page's own words, in a
/// form [`syntax::Rewidth`] does not read: `(diagram key, name, diagram, macro, why)`.
const REWIDTHS: &[(&str, &str, u8, u8, &str)] = &[
    (
        "SFPSTOCHRND",
        "RoundingMode",
        1,
        2,
        "\"On Wormhole, `RoundingMode` is a single bit (bit 21)\"",
    ),
    ("SFPSTOCHRNDi", "RoundingMode", 1, 2, "as `SFPSTOCHRND`"),
];

/// What the cross-check found, for reporting.
pub struct CrossCheck {
    /// Comparisons of a diagram with its macro, one for each chip the diagram is for.
    pub pairs: usize,
    /// Diagram keys no page embeds — none today.
    pub unembedded: Vec<String>,
    /// Keys whose section carries no syntax block, so only the diagram speaks.
    pub unchecked: Vec<String>,
    /// The macro of each checked key, or the macros where one diagram is several encodings.
    pub names: BTreeMap<String, Vec<String>>,
    used: BTreeSet<String>,
}

/// Check every diagram against the macro template beside it, for each chip it is drawn for.
///
/// The three comparisons, in increasing order of how hard they are to satisfy by
/// accident: field names, field widths and signedness, and — the one that matters —
/// **slot base agreement**. A macro argument is one slot of the word and `<< k`
/// places a term inside it, so each term implies `first_bit - k` for its slot's
/// base. Every term in a slot must imply the same base. Three terms agreeing on a
/// base is not something a transcription error produces.
///
/// Diagrams of Quasar alone are not compared: nothing here is generated from them.
pub fn cross_check(diagrams: &[Diagram], pages: &[Page]) -> Result<CrossCheck, String> {
    let by_key: BTreeMap<&str, &Diagram> = diagrams.iter().map(|d| (d.key.as_str(), d)).collect();
    let mut out = CrossCheck {
        pairs: 0,
        unembedded: Vec::new(),
        unchecked: Vec::new(),
        names: BTreeMap::new(),
        used: BTreeSet::new(),
    };
    let mut embedded = BTreeSet::new();
    let mut unchecked = BTreeSet::new();

    for page in pages {
        for d in &page.diagrams {
            embedded.insert(d.key.clone());
            let diagram = *by_key.get(d.key.as_str()).ok_or_else(|| {
                format!(
                    "{} embeds Bits32_{}.svg, which Bits32.py does not define",
                    page.path, d.key
                )
            })?;
            for chip in [Chips::WORMHOLE, Chips::BLACKHOLE] {
                if !d.chips.has(chip) {
                    continue;
                }
                let calls = page.calls_for(d, chip);
                if calls.is_empty() {
                    unchecked.insert(d.key.clone());
                    continue;
                }
                let beside = page.beside(d, chip);
                let index = beside.iter().position(|e| e.key == d.key).unwrap();
                // `RMWCIB` is one diagram with four macros -- `TT_RMWCIB0` through
                // `TT_RMWCIB3` -- because the digit is part of the opcode. They differ
                // only in that digit, so checking the first checks all four.
                // `SFPSTOCHRND` is the reverse: two forms, one macro that writes either.
                let call = if calls.len() == beside.len() {
                    calls[index]
                } else if calls.len() == 1
                    || (beside.len() == 1 && calls.iter().all(|c| c.slots == calls[0].slots))
                {
                    calls[0]
                } else {
                    return Err(format!(
                        "{}: {} diagram(s) but {} macro(s), and they are not all the same shape",
                        page.path,
                        beside.len(),
                        calls.len()
                    ));
                };
                compare(page, d, diagram, call, &mut out.used)?;
                out.pairs += 1;
                out.names.insert(
                    d.key.clone(),
                    if beside.len() == 1 {
                        calls.iter().map(|c| c.name.clone()).collect()
                    } else {
                        vec![call.name.clone()]
                    },
                );
            }
        }
    }
    out.unembedded = diagrams
        .iter()
        .map(|d| d.key.clone())
        .filter(|k| !embedded.contains(k))
        .collect();
    out.unchecked = unchecked.into_iter().collect();
    Ok(out)
}

/// Exceptions the cross-check did not need.
///
/// Only meaningful over the whole specification -- a single page naturally uses
/// almost none of them -- so it is a separate call rather than part of
/// [`cross_check`]. An exception nobody needs is as much a finding as a missing
/// one: it means the specification changed shape somewhere nobody looked.
pub fn stale_exceptions(report: &CrossCheck) -> Vec<String> {
    let pinned = PINNED_BY_MACRO
        .iter()
        .map(|(k, n, _)| format!("PINNED_BY_MACRO {k}.{n}"));
    let not_drawn = NOT_DRAWN
        .iter()
        .map(|(k, n, _)| format!("NOT_DRAWN {k}.{n}"));
    let rewidths = REWIDTHS
        .iter()
        .map(|(k, n, ..)| format!("REWIDTHS {k}.{n}"));
    pinned
        .chain(not_drawn)
        .chain(rewidths)
        .filter(|e| !report.used.contains(e))
        .collect()
}

fn compare(
    page: &Page,
    embedded: &Embedded,
    diagram: &Diagram,
    call: &MacroCall,
    used: &mut BTreeSet<String>,
) -> Result<(), String> {
    let where_ = format!("{} / Bits32_{}", page.path, diagram.key);

    // Slots run from the high bits down, and so do the diagram's named fields.
    let mut drawn: Vec<&DrawnField> = diagram
        .fields
        .iter()
        .filter(|f| matches!(f.label, Label::Named { .. }))
        .collect();
    drawn.sort_by_key(|f| std::cmp::Reverse(f.first_bit));
    let mut named = call.named();

    // Each exception applies only where the two do differ, so one that has stopped being
    // needed goes unused and is reported.
    drawn.retain(|f| {
        let name = field_name(f);
        let pinned = !named.iter().any(|(_, t)| term_name(t) == name)
            && PINNED_BY_MACRO
                .iter()
                .any(|(k, n, _)| *k == diagram.key && *n == name);
        if pinned {
            used.insert(format!("PINNED_BY_MACRO {}.{name}", diagram.key));
        }
        !pinned
    });
    named.retain(|(_, t)| {
        let name = term_name(t);
        let undrawn = !drawn.iter().any(|f| field_name(f) == name)
            && NOT_DRAWN
                .iter()
                .any(|(k, n, _)| *k == diagram.key && *n == name);
        if undrawn {
            used.insert(format!("NOT_DRAWN {}.{name}", diagram.key));
        }
        !undrawn
    });

    if named.len() != drawn.len() {
        return Err(format!(
            "{where_}: the diagram draws {} operand field(s) {:?}, the macro takes {} {:?}",
            drawn.len(),
            drawn.iter().map(field_name).collect::<Vec<_>>(),
            named.len(),
            named.iter().map(|(_, t)| term_name(t)).collect::<Vec<_>>(),
        ));
    }

    let mut slot_bases: BTreeMap<usize, BTreeSet<i32>> = BTreeMap::new();
    for (field, (slot, term)) in drawn.iter().zip(&named) {
        let (name, width, signed, shift) = match term {
            Term::Named {
                name,
                width,
                signed,
                shift,
            } => (name.as_str(), *width, *signed, *shift),
            Term::Literal { .. } => unreachable!("named() filters to Term::Named"),
        };
        let drawn_name = field_name(field);

        if drawn_name != name {
            return Err(format!(
                "{where_}: the diagram calls bits {}..={} `{drawn_name}`, the macro \
                 calls it `{name}`",
                field.first_bit,
                field.last_bit()
            ));
        }
        // "`AddrMod` is a `u3` rather than a `u2`": what the page says of this diagram
        // against the block it shares with another.
        let stated = embedded
            .rewidths
            .iter()
            .any(|r| r.name == name && r.to == field.width && r.from == width);
        let listed = REWIDTHS.iter().any(|(k, n, to, from, _)| {
            *k == diagram.key && *n == name && *to == field.width && *from == width
        });
        if listed {
            used.insert(format!("REWIDTHS {}.{name}", diagram.key));
        }
        if field.width != width && !stated && !listed {
            return Err(format!(
                "{where_}: `{drawn_name}` is {} bits in the diagram and {width} in the macro",
                field.width
            ));
        }
        if let Some(r) = embedded.rewidths.iter().find(|r| r.name == name) {
            if r.to != field.width {
                return Err(format!(
                    "{where_}: `{name}` is {} bits in the diagram, and the page says {}",
                    field.width, r.to
                ));
            }
        }
        if syntax::label_is_signed(&field.label) != signed {
            return Err(format!(
                "{where_}: the two sources disagree about whether `{drawn_name}` is signed \
                 (diagram: {}, macro: {signed})",
                syntax::label_is_signed(&field.label)
            ));
        }

        slot_bases
            .entry(*slot)
            .or_default()
            .insert(i32::from(field.first_bit) - i32::from(shift));
    }

    // The check worth having: within one macro argument, every term's shift must
    // place it at the position the diagram gives, relative to a single slot base.
    for (slot, bases) in slot_bases {
        if bases.len() > 1 {
            return Err(format!(
                "{where_}: argument {slot} packs terms whose shifts imply different slot \
                 bases {bases:?} — the two sources disagree about where those fields sit"
            ));
        }
    }
    Ok(())
}

fn field_name<'a>(f: &&'a DrawnField) -> &'a str {
    match &f.label {
        Label::Named { name, .. } => name,
        _ => unreachable!("filtered to Label::Named"),
    }
}

fn term_name<'a>(t: &&'a Term) -> &'a str {
    match t {
        Term::Named { name, .. } => name,
        Term::Literal { .. } => "<literal>",
    }
}
