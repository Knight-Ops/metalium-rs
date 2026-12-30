//! Emit `crates/tt-isa/src/isa/generated.rs`.
//!
//! Two layers, because they are not interchangeable. The **table** is what makes
//! table-wide invariants assertable — no two mode variants ambiguous, every field
//! inside its word — and what any future tooling would read. The per-instruction
//! **`const fn` encoders** are the call-site API, and they must be `const fn`
//! because the firmware encodes instructions at run time on the device, where there
//! is no allocator and no lookup by name.
//!
//! Encoders take their operands from the high bits of the word down. That is the
//! order the diagrams list fields in and the order the syntax blocks pass them, so
//! a call site reads like the specification.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use super::model::{Diagram, Label};
use super::provenance::Provenance;

/// Above this many operands, a positional call is a bug farm and the encoder gets
/// a builder instead. `UNPACR_Regular` has thirteen.
const POSITIONAL_LIMIT: usize = 4;

/// Documented fields the encoders do not offer: `(diagram key, field, why)`. The table has
/// them, so a word that sets one still decodes.
const WITHHELD: &[(&str, &str, &str)] = &[(
    "ZEROACC_BH",
    "Revert",
    "it marks rows as defined in one mode, which nothing here uses, and every other use is `NonContractualBehavior`",
)];

/// One emitted encoding. Usually one per diagram; `RMWCIB` is four.
struct Entry<'a> {
    diagram: &'a Diagram,
    /// The `Bits32.py` key, or the variant name where one diagram is several
    /// encodings.
    key: String,
    /// The `TT_*` macro name for this encoding specifically.
    mnemonic: String,
    opcode: u8,
}

pub struct Input<'a> {
    pub diagrams: &'a [Diagram],
    pub provenance: &'a BTreeMap<String, (Provenance, String)>,
    pub mnemonics: &'a BTreeMap<String, String>,
    pub variants: &'a BTreeMap<String, Vec<String>>,
    /// The gates that measured a documented layout, by key.
    pub corroborated: &'a BTreeMap<String, String>,
    pub spec_rev: &'a str,
}

/// The encodings, one an opcode, and the layouts that are no instruction.
fn entries<'a>(input: &Input<'a>) -> Result<(Vec<Entry<'a>>, Vec<&'a Diagram>), String> {
    let mut instructions: Vec<Entry<'_>> = Vec::new();
    let mut layouts = Vec::new();
    for d in input.diagrams {
        let Some(opcode_field) = d.opcode_field() else {
            layouts.push(d);
            continue;
        };
        match &opcode_field.label {
            Label::Fixed { value } => instructions.push(Entry {
                diagram: d,
                key: d.key.clone(),
                mnemonic: input
                    .mnemonics
                    .get(&d.key)
                    .cloned()
                    .unwrap_or_else(|| d.key.clone()),
                opcode: *value as u8,
            }),
            // `0xB3 + Index1` is an *addition*, not a bitfield: the four opcodes
            // are 0xB3 through 0xB6, and 0xB0, 0xB1 and 0xB2 belong to other
            // instructions entirely. Treating the digit as bits of the opcode byte
            // would have produced 0xB0..0xB3 and collided with three of them.
            //
            // The specification documents this as four macros, `TT_RMWCIB0`
            // through `TT_RMWCIB3`, so it is emitted as four encodings.
            Label::Computed { base, addend } => {
                let names = input.variants.get(&d.key).ok_or_else(|| {
                    format!(
                        "`{}` has the computed opcode `{base:#x} + {addend}` but its page \
                         documents no macro variants, so there is nothing to say how many \
                         encodings it is",
                        d.key
                    )
                })?;
                for (i, name) in names.iter().enumerate() {
                    let opcode = u8::try_from(*base as usize + i).map_err(|_| {
                        format!("`{}` variant {i} overflows the opcode byte", d.key)
                    })?;
                    instructions.push(Entry {
                        diagram: d,
                        key: name.clone(),
                        mnemonic: name.clone(),
                        opcode,
                    });
                }
            }
            Label::Named { .. } => return Err(format!("`{}`'s opcode field is an operand", d.key)),
        }
    }
    Ok((instructions, layouts))
}

/// Each encoding's name here by its key, and whether Blackhole supersedes it.
fn names<'a>(
    input: &Input<'_>,
    instructions: &'a [Entry<'_>],
) -> Result<BTreeMap<&'a str, (String, bool)>, String> {
    // Blackhole's form of an instruction takes the plain name; the Wormhole form it
    // supersedes is reachable, but only through `wormhole::`. That way `sfpstore`
    // cannot accidentally mean the encoding with `AddrMod` in the wrong place.
    let mut names: BTreeMap<&str, (String, bool)> = BTreeMap::new();
    let mut taken: BTreeMap<String, &str> = BTreeMap::new();
    for e in instructions {
        let (prov, _) = &input.provenance[&e.diagram.key];
        let superseded = matches!(prov, Provenance::SupersededOnBlackhole { .. });
        let base = if superseded {
            e.key.as_str()
        } else {
            e.key.strip_suffix("_BH").unwrap_or(&e.key)
        };
        let name = base.to_string();
        let scope = if superseded { "wormhole::" } else { "" };
        let scoped = format!("{scope}{name}");
        if let Some(other) = taken.insert(scoped.clone(), &e.key) {
            return Err(format!(
                "`{other}` and `{}` both want the name `{scoped}`",
                e.key
            ));
        }
        names.insert(&e.key, (name, superseded));
    }
    Ok(names)
}

pub fn render(input: &Input<'_>) -> Result<String, String> {
    let (instructions, layouts) = entries(input)?;
    let names = names(input, &instructions)?;
    let mut out = String::new();
    header(&mut out, input, instructions.len(), layouts.len());

    writeln!(out, "use super::{{Bits, DatumLayout, EncodeError, Field, Instruction, InstructionDef, Provenance}};\n").unwrap();

    // --- definitions -------------------------------------------------------
    writeln!(
        out,
        "/// Every instruction encoding, by name. Blackhole's form takes the plain\n\
         /// name; the Wormhole form it supersedes is under [`defs::wormhole`].\n\
         pub mod defs {{\n    use super::*;\n"
    )
    .unwrap();
    for e in &instructions {
        let (name, superseded) = &names[e.key.as_str()];
        if *superseded {
            continue;
        }
        emit_def(&mut out, input, e, name, "    ");
    }
    writeln!(
        out,
        "    /// Encodings Blackhole replaces. Present so that the difference is\n\
         \x20   /// visible and testable, not so that they can be used here.\n\
         \x20   pub mod wormhole {{\n        use super::super::*;\n"
    )
    .unwrap();
    for e in &instructions {
        let (name, superseded) = &names[e.key.as_str()];
        if !*superseded {
            continue;
        }
        emit_def(&mut out, input, e, name, "        ");
    }
    writeln!(out, "    }}\n}}\n").unwrap();

    // --- flat table --------------------------------------------------------
    writeln!(
        out,
        "/// Every instruction encoding, for table-wide checks.\n\
         pub static ALL: &[&InstructionDef] = &["
    )
    .unwrap();
    for e in &instructions {
        let (name, superseded) = &names[e.key.as_str()];
        let path = if *superseded {
            format!("defs::wormhole::{name}")
        } else {
            format!("defs::{name}")
        };
        writeln!(out, "    &{path},").unwrap();
    }
    writeln!(out, "];\n").unwrap();

    // --- datum layouts -----------------------------------------------------
    writeln!(
        out,
        "/// The documented bit layout of each datum type in `Src` and `Dst`.\n\
         ///\n\
         /// The coprocessor does not entirely follow IEEE 754, so conversions are\n\
         /// built against these rather than against assumptions.\n\
         pub mod datum {{\n    use super::*;\n"
    )
    .unwrap();
    for d in &layouts {
        emit_layout(&mut out, input, d);
    }
    writeln!(out, "}}\n").unwrap();
    writeln!(out, "/// Every datum layout, for table-wide checks.\npub static ALL_LAYOUTS: &[&DatumLayout] = &[").unwrap();
    for d in &layouts {
        writeln!(out, "    &datum::{},", d.key.to_uppercase()).unwrap();
    }
    writeln!(out, "];\n").unwrap();

    // --- encoders ----------------------------------------------------------
    writeln!(
        out,
        "/// `$value` as an operand of its field's width, or the refusal of the encoder it is in.\n\
         macro_rules! fitted {{\n    ($def:expr, $field:literal, $value:expr) => {{\n\
         \x20       match $def.operand($field, $value) {{\n\
         \x20           Ok(operand) => operand,\n            Err(e) => return Err(e),\n        }}\n    }};\n}}\n"
    )
    .unwrap();
    encoders(
        &mut out,
        &instructions,
        &names,
        "/// One encoder per instruction, taking its operands from the high bits of\n\
         /// the word down — the order the specification lists them in — as plain words, and\n\
         /// refusing one that does not fit its field. [`typed`] has the encoders that cannot refuse.",
        "encode",
        emit_encoder,
    );
    encoders(
        &mut out,
        &instructions,
        &names,
        "/// The encoders of [`encode`] for operands their types already hold to their\n\
         /// fields ([`Bits`]): there is nothing left to refuse, so each returns its instruction.",
        "typed",
        |out, e, name, scope, pad| emit_typed(out, e, name, &format!("defs{scope}"), pad),
    );

    Ok(out)
}

/// A module of one encoder an instruction, the forms Blackhole replaces in a `wormhole` of its own.
fn encoders(
    out: &mut String,
    instructions: &[Entry<'_>],
    names: &BTreeMap<&str, (String, bool)>,
    doc: &str,
    module: &str,
    emit: impl Fn(&mut String, &Entry<'_>, &str, &str, &str),
) {
    let forms = |out: &mut String, of_wormhole: bool, scope: &str, pad: &str| {
        for e in instructions {
            let (name, superseded) = &names[e.key.as_str()];
            if *superseded == of_wormhole {
                emit(out, e, name, scope, pad);
            }
        }
    };
    writeln!(out, "{doc}\npub mod {module} {{\n    use super::*;\n").unwrap();
    forms(out, false, "", "    ");
    writeln!(
        out,
        "    /// Encoders for the forms Blackhole replaces. Reaching one has to be\n\
         \x20   /// deliberate.\n\
         \x20   pub mod wormhole {{\n        use super::super::*;\n"
    )
    .unwrap();
    forms(out, true, "::wormhole", "        ");
    writeln!(out, "    }}\n}}\n").unwrap();
}

fn header(out: &mut String, input: &Input<'_>, instructions: usize, layouts: usize) {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (p, _) in input.provenance.values() {
        *counts.entry(p.variant_name()).or_default() += 1;
    }
    writeln!(
        out,
        "//! The Tensix instruction set, generated from `Diagrams/Src/Bits32.py`.\n\
         //!\n\
         //! **Do not edit.** Regenerate with `cargo xtask gen-isa`; CI checks that this\n\
         //! file matches the specification revision pinned in `PINS.toml`.\n\
         //!\n\
         //! Source: tt-isa-documentation `{}`,\n\
         //! {instructions} instruction encodings and {layouts} datum layouts, each\n\
         //! cross-checked against the `TT_*(…)` syntax block on the page that embeds\n\
         //! its diagram — an independently written description of the same bits.\n\
         //!\n\
         //! Provenance: {} documented for Blackhole and not Wormhole, {} documented for\n\
         //! both, {} superseded on Blackhole, {} drawn for Wormhole alone and therefore\n\
         //! **`UNVERIFIED`**, and {} **`MEASURED`** on ttsim or silicon where the\n\
         //! specification draws only Wormhole's layout (`xtask/src/gen_isa/Bits32_BH.py`).\n\
         //! {} of the documented ones were measured on Blackhole first, and the drawing is\n\
         //! held to it (`xtask/src/gen_isa/measured.rs`, `CORROBORATED`). Encodings of\n\
         //! Quasar alone are left out.\n\
         //!\n\
         //! Names are the `Bits32.py` diagram keys, so a name in the specification can\n\
         //! be found here without translation — except that a Blackhole-specific form\n\
         //! drops its `_BH` suffix and the Wormhole form it replaces moves into the\n\
         //! `wormhole` submodule, so the plain name is always the one to use here.\n\
         //! Names keep the specification's spelling, so a name in the documentation can\n\
         //! be searched for here without translation. That is why this module allows\n\
         //! globals that are not upper case.\n\
         #![allow(non_upper_case_globals)]\n\
         #![allow(clippy::unreadable_literal)]\n",
        input.spec_rev,
        counts.get("Blackhole").copied().unwrap_or(0),
        counts.get("SharedWithWormhole").copied().unwrap_or(0),
        counts.get("SupersededOnBlackhole").copied().unwrap_or(0),
        counts.get("WormholeOnly").copied().unwrap_or(0),
        counts.get("Measured").copied().unwrap_or(0),
        input.corroborated.len(),
    )
    .unwrap();
}

fn operands(d: &Diagram) -> Vec<(&str, &super::model::DrawnField)> {
    let mut v: Vec<_> = d
        .fields
        .iter()
        .filter_map(|f| match &f.label {
            Label::Named { name, .. } => Some((name.as_str(), f)),
            _ => None,
        })
        .collect();
    v.sort_by_key(|(_, f)| std::cmp::Reverse(f.first_bit));
    v
}

/// `Field::new(name, first_bit, width, signed, part)`.
///
/// `signed` stays its own parameter rather than being derived from `part` at
/// runtime: `Field::signed` is `const fn` on the encode path, and a string compare
/// there would be a needless risk.
///
/// Every other parenthesised qualifier becomes `part`. Dropping it is what made
/// `Dst32_FP32` carry two fields both called `Mantissa`, with nothing to say which
/// run was which -- and the runs do not reassemble in bit order, so the qualifier
/// is the only record of how they fit together.
fn field_expr(name: &str, f: &super::model::DrawnField) -> String {
    let (signed, part) = match &f.label {
        Label::Named { note: Some(n), .. } if n == "signed" => (true, "None".to_string()),
        Label::Named { note: Some(n), .. } => (false, format!("Some({n:?})")),
        _ => (false, "None".to_string()),
    };
    format!(
        "Field::new(\"{name}\", {}, {}, {signed}, {part})",
        f.first_bit, f.width
    )
}

/// The `Provenance` of a definition, as Rust.
fn provenance_expr(prov: &Provenance) -> String {
    match prov {
        Provenance::SupersededOnBlackhole { by } => {
            format!("Provenance::SupersededOnBlackhole {{ by: \"{by}\" }}")
        }
        Provenance::Measured {
            evidence,
            moved,
            dropped,
            widened,
            ..
        } => {
            let quoted = |v: &Vec<String>| {
                v.iter()
                    .map(|m| format!("\"{m}\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            format!(
                "Provenance::Measured {{ evidence: \"{evidence}\", moved: &[{}], dropped: &[{}], widened: &[{}] }}",
                quoted(moved),
                quoted(dropped),
                quoted(widened)
            )
        }
        other => format!("Provenance::{}", other.variant_name()),
    }
}

/// What a definition's documentation says of where its layout is from.
fn provenance_doc(key: &str, prov: &Provenance, page: &str) -> String {
    let doc = match prov {
        Provenance::Blackhole => format!("Documented for Blackhole in `{page}`."),
        Provenance::SharedWithWormhole => {
            format!("`{page}`, documented for Wormhole and Blackhole alike.")
        }
        Provenance::SupersededOnBlackhole { by } => format!(
            "**Wormhole's encoding**, from `{page}`. Blackhole replaces it with `{by}`; \
             use that instead."
        ),
        Provenance::WormholeOnly => format!(
            "**`UNVERIFIED`.** `{page}` gives this layout for Wormhole alone, so on Blackhole \
             it is a hypothesis at best until silicon or the simulator confirms it."
        ),
        Provenance::Measured {
            evidence,
            moved,
            dropped,
            widened,
            worded,
        } => {
            let ticked = |v: &Vec<String>| {
                v.iter()
                    .map(|m| format!("`{m}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let dropped = if dropped.is_empty() {
                String::new()
            } else {
                format!(
                    " {} {} not carried: {} bits hold something else on Blackhole and \
                     {} own position is unknown.",
                    ticked(dropped),
                    if dropped.len() == 1 { "is" } else { "are" },
                    if dropped.len() == 1 { "its" } else { "their" },
                    if dropped.len() == 1 { "its" } else { "their" },
                )
            };
            let widened = if widened.is_empty() {
                String::new()
            } else {
                format!(
                    " {} {} a different width on Blackhole.",
                    ticked(widened),
                    if widened.len() == 1 { "has" } else { "have" },
                )
            };
            let moved = if moved.is_empty() {
                String::new()
            } else {
                format!(
                    ", and on Blackhole {} sit{} elsewhere",
                    ticked(moved),
                    if moved.len() == 1 { "s" } else { "" }
                )
            };
            let remaining = if *worded {
                "The page gives Blackhole's layout in words, and they agree."
            } else {
                "Every other field is carried from that diagram and is as unverified as it was. Re-derive on silicon."
            };
            format!(
                "**`MEASURED`** on ttsim or silicon by `{evidence}`: the only diagram is \
                 Wormhole's (`{page}`){moved}.{widened}{dropped} {remaining}"
            )
        }
    };

    match (prov, key) {
        (Provenance::Measured { evidence, .. }, "UNPACR_NOP_SETDVALID_BH") => format!(
            "**`MEASURED`** on Blackhole silicon by `{evidence}`. Replaces Wormhole fixed mode 7 with the bounded non-clearing publication profile 0x1e9; only WhichUnpacker varies. C1/C2 retirement and C5/C6 ownership waits remain required. ttsim refuses this format-selector flavor. `{page}` describes it as measured (no datum written, the bank given to the Matrix Unit) and calls it `UnsupportedFunctionality`."
        ),
        _ => doc,
    }
}

fn emit_def(out: &mut String, input: &Input<'_>, e: &Entry<'_>, name: &str, pad: &str) {
    let d = e.diagram;
    let (prov, page) = &input.provenance[&d.key];

    let ops = operands(d);
    let fields: Vec<String> = ops.iter().map(|(n, f)| field_expr(n, f)).collect();
    let fixed: Vec<String> = d
        .fields
        .iter()
        .filter_map(|f| match &f.label {
            // The opcode is carried separately.
            Label::Fixed { .. } if f.first_bit == 24 && f.width == 8 => None,
            Label::Fixed { value } => Some(format!(
                "(Field::new(\"\", {}, {}, false, None), {value})",
                f.first_bit, f.width
            )),
            _ => None,
        })
        .collect();

    // What the encoder leaves out has to be said where the encoding is looked up.
    let withheld: String = WITHHELD
        .iter()
        .filter(|(k, ..)| *k == d.key)
        .map(|(_, f, why)| format!(" The encoder does not offer `{f}`: {why}."))
        .collect();
    let corroborated = match input.corroborated.get(&d.key) {
        Some(gates) => format!(" Measured the same on Blackhole by `{gates}`."),
        None => String::new(),
    };

    let prov_expr = provenance_expr(prov);
    let mnemonic = &e.mnemonic;
    let doc = provenance_doc(&e.key, prov, page);

    writeln!(out, "{pad}/// `{}`. {doc}{corroborated}{withheld}", e.key).unwrap();
    writeln!(
        out,
        "{pad}pub static {name}: InstructionDef = InstructionDef::new(\n\
         {pad}    \"{}\",\n{pad}    \"{mnemonic}\",\n{pad}    {:#04x},\n\
         {pad}    &[{}],\n{pad}    &[{}],\n{pad}    {:#010x},\n{pad}    {prov_expr},\n\
         {pad}    \"{page}\",\n{pad});",
        e.key,
        e.opcode,
        fields.join(", "),
        fixed.join(", "),
        unspecified(d),
    )
    .unwrap();
    out.push('\n');
}

/// Bits no field claims, excluding the opcode byte.
fn unspecified(d: &Diagram) -> u32 {
    d.undrawn() & 0x00FF_FFFF
}

fn emit_layout(out: &mut String, input: &Input<'_>, d: &Diagram) {
    let (_, page) = &input.provenance[&d.key];
    let fields: Vec<String> = operands(d).iter().map(|(n, f)| field_expr(n, f)).collect();
    // The must-be-zero padding `Src` formats carry between mantissa and exponent.
    // Without it the table describes 16 of a 19-bit datum, and code building a
    // datum has no way to learn which bits to leave alone. Datums have no opcode,
    // so unlike `emit_def` there is nothing to exclude here.
    let fixed: Vec<String> = d
        .fields
        .iter()
        .filter_map(|f| match &f.label {
            Label::Fixed { value } => Some(format!(
                "(Field::new(\"\", {}, {}, false, None), {value})",
                f.first_bit, f.width
            )),
            _ => None,
        })
        .collect();
    writeln!(out, "    /// `{}`, from `{page}`.", d.key).unwrap();
    writeln!(
        out,
        "    pub static {}: DatumLayout = DatumLayout::new(\"{}\", {}, &[{}], &[{}], \"{page}\");\n",
        d.key.to_uppercase(),
        d.key,
        d.nbits,
        fields.join(", "),
        fixed.join(", "),
    )
    .unwrap();
}

/// One operand an encoder takes.
struct Arg {
    /// Its index in the definition's fields, which hold the withheld ones too.
    index: usize,
    name: String,
    width: u8,
}

/// The operands the encoders of `d` offer.
fn offered(d: &Diagram) -> Vec<Arg> {
    operands(d)
        .iter()
        .enumerate()
        .filter(|(_, (n, _))| !WITHHELD.iter().any(|(k, f, _)| *k == d.key && f == n))
        .map(|(index, (n, f))| Arg {
            index,
            name: snake(n),
            width: f.width,
        })
        .collect()
}

/// The instruction word of `args`, each read as `value` says.
fn word_expr(name: &str, defs: &str, args: &[Arg], value: impl Fn(&str) -> String) -> String {
    let placed = args.iter().map(|a| {
        format!(
            " | def.fields()[{}].place({}.get())",
            a.index,
            value(&a.name)
        )
    });
    format!(
        "let def = &{defs}::{name};\nInstruction::new(def.skeleton(){}, def)",
        placed.collect::<String>()
    )
}

/// The encoder whose operands' types hold them to their fields, so that it has nothing to refuse.
fn emit_typed(out: &mut String, e: &Entry<'_>, name: &str, defs: &str, pad: &str) {
    let args = offered(e.diagram);
    if args.len() <= POSITIONAL_LIMIT {
        let params: Vec<String> = args
            .iter()
            .map(|a| format!("{}: Bits<{}>", a.name, a.width))
            .collect();
        writeln!(
            out,
            "{pad}/// `{}`.\n{pad}pub const fn {}({}) -> Instruction {{\n{}\n{pad}}}\n",
            e.key,
            snake(name),
            params.join(", "),
            word_expr(name, defs, &args, str::to_string),
        )
        .unwrap();
        return;
    }
    let ty = camel(name);
    let fields: String = args
        .iter()
        .map(|a| format!("{pad}    pub {}: Bits<{}>,\n", a.name, a.width))
        .collect();
    let zeros: String = args
        .iter()
        .map(|a| format!("{pad}        {}: Bits::ZERO,\n", a.name))
        .collect();
    writeln!(
        out,
        "{pad}/// `{}`'s operands, by name.\n\
         {pad}#[derive(Copy, Clone, Debug, Eq, PartialEq)]\n\
         {pad}pub struct {ty} {{\n{fields}{pad}}}\n\n\
         {pad}impl {ty} {{\n\
         {pad}    /// Every operand zero. Fixed bits are added by [`Self::encode`].\n\
         {pad}    pub const ZERO: Self = {ty} {{\n{zeros}{pad}    }};\n\n\
         {pad}    pub const fn encode(self) -> Instruction {{\n{}\n{pad}    }}\n\
         {pad}}}\n",
        e.key,
        word_expr(name, defs, &args, |a| format!("self.{a}")),
    )
    .unwrap();
}

/// The encoder of plain words: each held to its field, then the one of [`emit_typed`].
fn emit_encoder(out: &mut String, e: &Entry<'_>, name: &str, scope: &str, pad: &str) {
    let args = offered(e.diagram);
    let defs = format!("defs{scope}");
    let typed = format!("typed{scope}");

    if args.len() <= POSITIONAL_LIMIT {
        let fn_name = snake(name);
        let names: Vec<&str> = args.iter().map(|a| a.name.as_str()).collect();
        let params: Vec<String> = names.iter().map(|n| format!("{n}: u32")).collect();
        let fitted: String = args
            .iter()
            .map(|a| {
                format!(
                    "let {0} = fitted!({defs}::{name}, {1}, {0});\n",
                    a.name, a.index
                )
            })
            .collect();
        writeln!(
            out,
            "{pad}/// `{}`.\n\
             {pad}pub const fn {fn_name}({}) -> Result<Instruction, EncodeError> {{\n\
             {fitted}Ok({typed}::{fn_name}({}))\n{pad}}}\n",
            e.key,
            params.join(", "),
            names.join(", "),
        )
        .unwrap();
        return;
    }

    // Too many operands to pass positionally without inviting a transposition.
    let ty = camel(name);
    writeln!(
        out,
        "{pad}/// `{}`, built field by field.\n\
         {pad}///\n\
         {pad}/// {} operands is too many to pass positionally without inviting a\n\
         {pad}/// transposition, so each is named: `{ty}::ZERO.{}(1).encode()`.",
        e.key,
        args.len(),
        args[0].name
    )
    .unwrap();
    writeln!(out, "{pad}#[derive(Copy, Clone, Debug, Eq, PartialEq)]").unwrap();
    writeln!(out, "{pad}pub struct {ty} {{").unwrap();
    for Arg { name, .. } in &args {
        writeln!(out, "{pad}    {name}: u32,").unwrap();
    }
    writeln!(out, "{pad}}}\n").unwrap();
    writeln!(out, "{pad}impl {ty} {{").unwrap();
    writeln!(
        out,
        "{pad}    /// Every operand zero. Fixed bits are added by [`Self::encode`]."
    )
    .unwrap();
    writeln!(out, "{pad}    pub const ZERO: Self = {ty} {{").unwrap();
    for Arg { name, .. } in &args {
        writeln!(out, "{pad}        {name}: 0,").unwrap();
    }
    writeln!(out, "{pad}    }};\n").unwrap();
    for Arg { name, .. } in &args {
        writeln!(
            out,
            "{pad}    pub const fn {name}(mut self, value: u32) -> Self {{\n\
             {pad}        self.{name} = value;\n\
             {pad}        self\n\
             {pad}    }}\n"
        )
        .unwrap();
    }
    let fitted: String = args
        .iter()
        .map(|a| {
            format!(
                "{0}: fitted!({defs}::{name}, {1}, self.{0}),\n",
                a.name, a.index
            )
        })
        .collect();
    writeln!(
        out,
        "{pad}    /// The operands, each held to its field.\n\
         {pad}    pub const fn checked(self) -> Result<{typed}::{ty}, EncodeError> {{\n\
         Ok({typed}::{ty} {{\n{fitted}}})\n{pad}    }}\n\n\
         {pad}    pub const fn encode(self) -> Result<Instruction, EncodeError> {{\n\
         match self.checked() {{\nOk(operands) => Ok(operands.encode()),\nErr(e) => Err(e),\n}}\n\
         {pad}    }}\n\
         {pad}}}\n"
    )
    .unwrap();
}

/// `SFPSTORE_BH` -> `sfpstore_bh`, `WhichPackers` -> `which_packers`.
fn snake(s: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = s.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        if c.is_ascii_uppercase() {
            let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
            let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
            let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            let prev_upper = i > 0 && chars[i - 1].is_ascii_uppercase();
            if (prev_lower || prev_digit || (prev_upper && next_lower)) && !out.ends_with('_') {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(*c);
        }
    }
    let out = out.to_ascii_lowercase();
    // `type`, `mod` and friends cannot be identifiers.
    if matches!(out.as_str(), "type" | "mod" | "ref" | "move" | "box" | "in") {
        format!("{out}_")
    } else {
        out
    }
}

fn camel(s: &str) -> String {
    snake(s)
        .split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut c = p.chars();
            match c.next() {
                Some(f) => f.to_ascii_uppercase().to_string() + c.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

/// Keys that must not collide once `_BH` suffixes are dropped.
#[allow(dead_code)]
pub fn name_collisions(diagrams: &[Diagram]) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut dup = BTreeSet::new();
    for d in diagrams {
        let base = d.key.strip_suffix("_BH").unwrap_or(&d.key);
        if !seen.insert(base.to_string()) {
            dup.insert(base.to_string());
        }
    }
    dup
}
