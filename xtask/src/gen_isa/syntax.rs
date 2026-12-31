//! The specification's second description of the instruction set, and which chip each
//! part of it speaks for.
//!
//! Every page that documents an encoding embeds its diagram —
//! `![](../../Diagrams/Out/Bits32_<KEY>.svg)` — which is what maps a diagram key
//! to a page, mechanically and without guessing. Those pages also carry a
//! `## Syntax` block: a hand-written C macro call template for a human to copy.
//!
//! ```c
//! TT_SETDMAREG(/* u2 */ ResultSize,
//!            ((/* u4 */ WhichPackers) << 7) +
//!            ((/* u4 */ InputSource ) << 3) +
//!              /* u3 */ InputHalfReg,
//!              1,
//!              /* u7 */ ResultHalfReg)
//! ```
//!
//! # What this is worth checking against
//!
//! Field names and widths are the obvious content, and they are the weaker half.
//! The valuable part is the **shifts**. Each argument is one slot of the
//! instruction word, slots run from high bits to low, and `<< k` places a term
//! within its slot. So a slot with several terms states their *relative* positions
//! — and the diagram states their absolute ones. Subtracting gives the slot's base,
//! independently, once per term; every term in a slot must imply the same base.
//!
//! `SETDMAREG_Special` above is the example: the diagram puts `WhichPackers` at bit
//! 15, `InputSource` at 11 and `InputHalfReg` at 8, and the macro's shifts of 7, 3
//! and 0 make all three imply a slot base of 8. Nothing but agreement produces that.
//!
//! Two further things fall out for free: literal arguments (`TT_ATCAS(0, …, 0, …)`)
//! name bits the diagram leaves undrawn, and `/* iN */` states signedness, which the
//! diagram spells as an `(signed)` annotation on the label.
//!
//! # Which chip
//!
//! One page describes Wormhole, Blackhole and Quasar together. `TensixTile/README.md`
//! states the convention ([`CONVENTION`], which `super::load` checks is still there): a
//! page says where the chips differ, says which of them lack the instruction, and says so
//! near its top if it describes only some of them. So a diagram or syntax block is, in
//! this order:
//!
//! 1. for the chips its introduction names (`On Blackhole, …, giving this encoding:`), or
//!    the heading it is under (`## Blackhole`, `(Blackhole only)`);
//! 2. otherwise for every chip the page (or its section) does not say lacks the
//!    instruction, less those that another block of the section replaces it on.
//!
//! An introduction that names a chip in a form not listed here is an error: guessing would
//! hand one chip's layout to another, which is the fault this table exists to prevent.

use super::model::Label;

/// `TensixTile/README.md`'s statement of what a page that names no chip means.
pub const CONVENTION: &str = "each one describes Wormhole, Blackhole and Quasar together, \
     says where they differ, and says which of them lack the instruction or feature it \
     describes. A page that describes only some of them says which near its top.";

/// A set of the documented chips.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chips(u8);

impl Chips {
    pub const NONE: Chips = Chips(0);
    pub const WORMHOLE: Chips = Chips(1);
    pub const BLACKHOLE: Chips = Chips(2);
    pub const QUASAR: Chips = Chips(4);
    pub const ALL: Chips = Chips(7);

    pub fn has(self, other: Chips) -> bool {
        self.0 & other.0 == other.0
    }
    pub fn with(self, other: Chips) -> Chips {
        Chips(self.0 | other.0)
    }
    pub fn without(self, other: Chips) -> Chips {
        Chips(self.0 & !other.0)
    }
}

const NAMES: [(&str, Chips); 3] = [
    ("Wormhole", Chips::WORMHOLE),
    ("Blackhole", Chips::BLACKHOLE),
    ("Quasar", Chips::QUASAR),
];

/// A width the introduction of a diagram states against the syntax block:
/// "`AddrMod` is a `u3` rather than a `u2`".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rewidth {
    pub name: String,
    pub to: u8,
    pub from: u8,
}

/// One embedded diagram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Embedded {
    pub key: String,
    pub chips: Chips,
    /// Introduced as a further form ("also with") rather than a replacement.
    pub also: bool,
    pub rewidths: Vec<Rewidth>,
    /// Headings above it, less its own `Encoding`.
    section: String,
    explicit: bool,
}

/// One syntax block, or one macro given in a sentence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Syntax {
    pub calls: Vec<MacroCall>,
    pub chips: Chips,
    section: String,
    explicit: bool,
}

/// A layout a page gives in a sentence instead of a diagram: "On Blackhole, `Mode` is
/// bits 1:0, `ClearValue` bits 3:2, …".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Worded {
    pub chips: Chips,
    pub fields: Vec<WordedField>,
}

/// `(name, first bit, width)`.
type WordedField = (String, u8, u8);

/// One page of the specification that documents an encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    /// Path relative to the specification root, e.g.
    /// `TensixTile/TensixCoprocessor/PACR.md`.
    pub path: String,
    /// In the order the page embeds them.
    pub diagrams: Vec<Embedded>,
    /// In order. Empty if the page has no syntax block.
    pub syntaxes: Vec<Syntax>,
    pub worded: Vec<Worded>,
}

impl Page {
    /// The syntax blocks that apply to `d` on `chip`: those of its section.
    pub fn calls_for(&self, d: &Embedded, chip: Chips) -> Vec<&MacroCall> {
        self.syntaxes
            .iter()
            .filter(|s| s.section == d.section && s.chips.has(chip))
            .flat_map(|s| &s.calls)
            .collect()
    }

    /// The diagrams beside `d` on `chip`, itself included.
    pub fn beside(&self, d: &Embedded, chip: Chips) -> Vec<&Embedded> {
        self.diagrams
            .iter()
            .filter(|e| e.section == d.section && e.chips.has(chip))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MacroCall {
    /// Without the `TT_`, `TTI_` or `TT_OP_` prefix.
    pub name: String,
    /// One per argument, from the high bits of the word down.
    pub slots: Vec<Slot>,
}

pub type Slot = Vec<Term>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    /// `/* u4 */ WhichPackers`, possibly shifted within its slot.
    Named {
        name: String,
        width: u8,
        signed: bool,
        shift: u8,
    },
    /// A constant the caller is told to pass. These name bits the diagram leaves
    /// undrawn, which is the only place that information exists.
    Literal { value: u32, shift: u8 },
}

impl MacroCall {
    /// Named terms in order, paired with the index of the slot they came from.
    pub fn named(&self) -> Vec<(usize, &Term)> {
        self.slots
            .iter()
            .enumerate()
            .flat_map(|(i, slot)| {
                slot.iter()
                    .filter(|t| matches!(t, Term::Named { .. }))
                    .map(move |t| (i, t))
            })
            .collect()
    }
}

const DIAGRAM: &str = "Diagrams/Out/Bits32_";

/// Parse one markdown page, returning `None` if it documents no encoding. `describes` is
/// the chips a page in that place of the tree is about when it says nothing.
pub fn parse_page(path: &str, source: &str, describes: Chips) -> Result<Option<Page>, String> {
    if !source.contains(DIAGRAM) {
        return Ok(None);
    }
    let mut reader = Reader {
        page: Page {
            path: path.to_string(),
            diagrams: Vec::new(),
            syntaxes: Vec::new(),
            worded: Vec::new(),
        },
        heads: Headings::of_page(describes),
        intro: String::new(),
    };
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        let level = line.bytes().take_while(|&b| b == b'#').count();
        if line.starts_with("```") {
            let mut block = String::new();
            loop {
                let l = lines
                    .next()
                    .ok_or_else(|| fail(path, line, "a code block is never closed"))?;
                if l.starts_with("```") {
                    break;
                }
                block.push_str(l);
                block.push('\n');
            }
            reader.code(&block)?;
        } else if level > 1 && line.as_bytes().get(level) == Some(&b' ') {
            reader.heading(level, line[level..].trim())?;
        } else if let Some(at) = line.find(DIAGRAM) {
            let key = line[at + DIAGRAM.len()..]
                .split_once(".svg")
                .ok_or_else(|| fail(path, line, "an embedded diagram is not an SVG"))?
                .0;
            reader.diagram(key)?;
        } else if !line.trim().is_empty() && !line.starts_with('#') {
            // The pages keep each paragraph on one line.
            reader.paragraph(line.trim())?;
        }
    }
    let mut page = reader.page;
    page.settle_implied_chips();
    page.check_names()?;
    Ok(Some(page))
}

/// What is wrong with a page, and the text it is wrong in.
fn fail(path: &str, text: &str, why: &str) -> String {
    let text: String = text.chars().take(160).collect();
    format!("{path}: {why}: `{text}`")
}

struct Heading {
    level: usize,
    title: String,
    /// What it says about the chips, narrowed by a "does not have" sentence under it.
    chips: Chips,
}

/// The headings a line is under.
struct Headings {
    /// The page itself, which has no title and is never closed.
    page: Heading,
    open: Vec<Heading>,
}

impl Headings {
    fn of_page(chips: Chips) -> Self {
        Headings {
            page: Heading {
                level: 1,
                title: String::new(),
                chips,
            },
            open: Vec::new(),
        }
    }

    fn last(&self) -> &Heading {
        self.open.last().unwrap_or(&self.page)
    }

    fn last_mut(&mut self) -> &mut Heading {
        self.open.last_mut().unwrap_or(&mut self.page)
    }

    /// Close those a heading of `level` ends.
    fn close(&mut self, level: usize) {
        self.open.retain(|h| h.level < level);
    }

    /// The headings above an item, less the `Syntax` or `Encoding` it is directly under:
    /// what a diagram and its syntax block have in common.
    fn section(&self) -> String {
        self.open
            .iter()
            .map(|h| h.title.as_str())
            .filter(|t| !matches!(*t, "" | "Syntax" | "Encoding"))
            .collect::<Vec<_>>()
            .join(" / ")
    }
}

/// A page, as far as it is read.
struct Reader {
    page: Page,
    heads: Headings,
    /// The last paragraph, which introduces a diagram or block that follows it. Items in a
    /// row share it.
    intro: String,
}

impl Reader {
    fn fail(&self, text: &str, why: &str) -> String {
        fail(&self.page.path, text, why)
    }

    /// The chips the introduction gives the next item to, and whether as a further form.
    fn introduced(&self) -> Result<(Option<Chips>, bool), String> {
        introduced(&self.intro).map_err(|why| self.fail(&self.intro, &why))
    }

    /// A code block, which counts under a `Syntax` heading.
    fn code(&mut self, block: &str) -> Result<(), String> {
        if self.heads.last().title != "Syntax" {
            return Ok(());
        }
        let (named, _) = self.introduced()?;
        self.page.syntaxes.push(Syntax {
            calls: parse_block(&self.page.path, block)?,
            chips: named.unwrap_or_else(|| self.heads.last().chips),
            section: self.heads.section(),
            explicit: named.is_some(),
        });
        Ok(())
    }

    fn heading(&mut self, level: usize, title: &str) -> Result<(), String> {
        self.heads.close(level);
        let chips = match heading_chips(title) {
            Some(own) => own,
            None if title.contains(" only)") => {
                return Err(self.fail(title, "a heading limits itself in a form not known"))
            }
            None => self.heads.last().chips,
        };
        self.heads.open.push(Heading {
            level,
            title: title.to_string(),
            chips,
        });
        self.intro.clear();
        Ok(())
    }

    fn diagram(&mut self, key: &str) -> Result<(), String> {
        let (named, also) = self.introduced()?;
        self.page.diagrams.push(Embedded {
            key: key.to_string(),
            chips: named.unwrap_or_else(|| self.heads.last().chips),
            also,
            rewidths: rewidths(&self.intro),
            section: self.heads.section(),
            explicit: named.is_some(),
        });
        Ok(())
    }

    /// An ordinary paragraph: it may say which chips lack what it stands under, or give a syntax or a layout in words.
    fn paragraph(&mut self, text: &str) -> Result<(), String> {
        self.intro = text.to_string();
        if let Some(lacking) = lacks(text).map_err(|why| self.fail(text, &why))? {
            let under = self.heads.last_mut();
            under.chips = under.chips.without(lacking);
        }
        let Some((named, rest)) = on(text) else {
            return Ok(());
        };
        match self.heads.last().title.as_str() {
            "Syntax" if !text.ends_with(':') => match rest.split_once("the syntax is `TT") {
                Some((_, call)) => {
                    let call = call
                        .split_once('`')
                        .ok_or_else(|| self.fail(text, "a macro in a sentence is never closed"))?
                        .0;
                    self.page.syntaxes.push(Syntax {
                        calls: vec![parse_call(&self.page.path, &format!("TT{call}"))?],
                        chips: named,
                        section: self.heads.section(),
                        explicit: true,
                    });
                }
                None if named == Chips::QUASAR || rest.starts_with("there is no syntax to") => {}
                None => {
                    return Err(self.fail(text, "a syntax given in words that are not known"));
                }
            },
            "Encoding" if named.has(Chips::BLACKHOLE) => {
                if let Some(fields) = in_words(rest).map_err(|why| self.fail(text, &why))? {
                    self.page.worded.push(Worded {
                        chips: named,
                        fields,
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl Page {
    /// A block that names no chip stands for all the page describes but those that another
    /// of its section is given for instead.
    fn settle_implied_chips(&mut self) {
        let replaced = |s: &str| {
            self.diagrams
                .iter()
                .filter(|d| d.explicit && !d.also && d.section == s)
                .fold(Chips::NONE, |c, d| c.with(d.chips))
        };
        let taken: Vec<Chips> = self.diagrams.iter().map(|d| replaced(&d.section)).collect();
        for (d, taken) in self.diagrams.iter_mut().zip(taken) {
            if !d.explicit {
                d.chips = d.chips.without(taken);
            }
        }
        let replaced = |section: &str| {
            self.syntaxes
                .iter()
                .filter(|s| s.explicit && s.section == section)
                .fold(Chips::NONE, |c, s| c.with(s.chips))
        };
        let taken: Vec<Chips> = self.syntaxes.iter().map(|s| replaced(&s.section)).collect();
        for (s, taken) in self.syntaxes.iter_mut().zip(taken) {
            if !s.explicit {
                s.chips = s.chips.without(taken);
            }
        }
    }

    /// A key's own suffix is a naming habit, not a statement, so it decides nothing; but
    /// where the two disagree, one of them has been misread.
    fn check_names(&self) -> Result<(), String> {
        for d in &self.diagrams {
            let wormhole = d.chips.has(Chips::WORMHOLE);
            if (d.key.ends_with("_BH") && (wormhole || !d.chips.has(Chips::BLACKHOLE)))
                || (d.key.ends_with("_Quasar") && d.chips != Chips::QUASAR)
            {
                return Err(format!(
                    "{}: `{}` is read as being for {:?}, which its name contradicts",
                    self.path, d.key, d.chips
                ));
            }
        }
        Ok(())
    }
}

/// `Blackhole`, or `Zaamo operations (Blackhole only)`.
fn heading_chips(text: &str) -> Option<Chips> {
    let named = match text.rsplit_once(" (") {
        Some((_, note)) => note.strip_suffix(" only)")?,
        None => text,
    };
    match chip_list(named)? {
        (chips, "") => Some(chips),
        _ => None,
    }
}

/// `Wormhole`, `Wormhole and Blackhole`, `Wormhole, Blackhole and Quasar` at the start of
/// `text`, and what follows.
fn chip_list(text: &str) -> Option<(Chips, &str)> {
    let mut chips = Chips::NONE;
    let mut rest = text;
    loop {
        let (name, chip) = NAMES.iter().find(|(n, _)| rest.starts_with(n))?;
        chips = chips.with(*chip);
        rest = &rest[name.len()..];
        let next = rest
            .strip_prefix(" and ")
            .or_else(|| rest.strip_prefix(", "))
            .filter(|r| NAMES.iter().any(|(n, _)| r.starts_with(n)));
        match next {
            Some(r) => rest = r,
            None => return Some((chips, rest)),
        }
    }
}

/// "On Blackhole, …": the chips, and the rest of the sentence.
fn on(text: &str) -> Option<(Chips, &str)> {
    let (chips, rest) = chip_list(text.strip_prefix("On ")?)?;
    Some((
        chips,
        rest.strip_prefix(", ").unwrap_or_else(|| rest.trim_start()),
    ))
}

/// The chips an introduction gives a diagram or syntax block to, and whether as a further
/// form. `None` if it names none.
fn introduced(intro: &str) -> Result<(Option<Chips>, bool), String> {
    // "On Wormhole, … a single bit. On Blackhole and Quasar it is two, giving these:"
    let last = intro.rsplit(". ").next().unwrap_or(intro);
    if !NAMES.iter().any(|(n, _)| last.contains(n)) {
        return Ok((None, false));
    }
    if !intro.trim_end_matches('*').ends_with(':') {
        return Err(
            "the paragraph before a diagram or syntax block names a chip, but does \
                    not introduce it"
                .into(),
        );
    }
    if let Some((chips, rest)) = on(last) {
        return Ok((Some(chips), rest.starts_with("also ")));
    }
    // `**MXFP4_2x (Quasar only):**`
    if let Some((_, note)) = last.split_once('(') {
        if let Some((chips, rest)) = chip_list(note) {
            if rest.starts_with(" only)") {
                return Ok((Some(chips), false));
            }
        }
    }
    Err("an introduction names a chip in a form not known".into())
}

/// "Wormhole and Blackhole do not have this instruction": the chips that lack what the
/// page or section describes.
fn lacks(paragraph: &str) -> Result<Option<Chips>, String> {
    for (at, _) in paragraph.match_indices(" not have ") {
        // The sentence it is in.
        let start = paragraph[..at].rfind(". ").map_or(0, |i| i + 2);
        let Some((chips, verb)) = chip_list(&paragraph[start..]) else {
            continue;
        };
        if !verb.starts_with(" do not have ") && !verb.starts_with(" does not have ") {
            continue;
        }
        let what = &paragraph[at + " not have ".len()..];
        if what.starts_with("this instruction")
            || what.starts_with("these instructions")
            // `UNPACR_Regular.md`, by the instruction's name.
            || what.starts_with("`UNPACR`.")
        {
            return Ok(Some(chips));
        }
        // "do not have `SrcS`", "does not have this mode": of a part of the page, which is
        // no encoding's absence unless it is worded so.
        if what.starts_with("this encoding") || what.starts_with("this syntax") {
            return Err("an encoding's absence in a form not known".into());
        }
    }
    Ok(None)
}

/// Every "`AddrMod` is a `u3` rather than a `u2`" of an introduction.
fn rewidths(intro: &str) -> Vec<Rewidth> {
    let mut out = Vec::new();
    for (at, _) in intro.match_indices("` is a `u") {
        let name = intro[..at].rsplit('`').next().unwrap_or("");
        let rest = &intro[at + "` is a `u".len()..];
        let Some((to, rest)) = rest.split_once('`') else {
            continue;
        };
        let Some(from) = rest
            .strip_prefix(" rather than a `u")
            .and_then(|r| r.split_once('`'))
        else {
            continue;
        };
        if let (Ok(to), Ok(from)) = (to.parse(), from.0.parse()) {
            out.push(Rewidth {
                name: name.to_string(),
                to,
                from,
            });
        }
    }
    out
}

/// "`Mode` is bits 1:0, `ClearValue` bits 3:2, `BothBanks` bit 4": a layout in words.
/// `None` if the sentence gives no bit. A clause of any other form is an error.
fn in_words(text: &str) -> Result<Option<Vec<WordedField>>, String> {
    if !text.contains("` is bit") {
        return Ok(None);
    }
    let first = text.split([';', '.']).next().unwrap_or(text);
    let mut fields = Vec::new();
    for clause in first.split(", ").flat_map(|c| c.split(" and ")) {
        let field = clause.trim().strip_prefix('`').and_then(|c| {
            let (name, bits) = c.split_once("` ")?;
            let bits = bits.strip_prefix("is ").unwrap_or(bits);
            let bits = bits
                .strip_prefix("bits ")
                .or_else(|| bits.strip_prefix("bit "))?;
            let (high, low) = bits.split_once(':').unwrap_or((bits, bits));
            let (high, low): (u8, u8) = (high.parse().ok()?, low.parse().ok()?);
            Some((
                name.to_string(),
                low,
                high.checked_sub(low)?.checked_add(1)?,
            ))
        });
        fields.push(field.ok_or_else(|| {
            format!("a layout in words has the clause `{clause}`, whose form is not known")
        })?);
    }
    Ok(Some(fields))
}

/// Split a syntax block into macro calls and parse each.
fn parse_block(path: &str, block: &str) -> Result<Vec<MacroCall>, String> {
    let mut calls = Vec::new();
    let mut current = String::new();
    for line in block.lines() {
        // "// Blackhole only", "// Set SrcA or SrcB to zero": for the reader.
        let line = line.split("//").next().unwrap_or(line);
        if is_call_start(line) && !current.trim().is_empty() {
            calls.push(parse_call(path, &current)?);
            current.clear();
        }
        current.push_str(line);
        current.push('\n');
    }
    if !current.trim().is_empty() {
        calls.push(parse_call(path, &current)?);
    }
    Ok(calls)
}

fn is_call_start(line: &str) -> bool {
    ["TT_", "TTI_", "TT_OP_"]
        .iter()
        .any(|p| line.starts_with(p))
}

fn parse_call(path: &str, text: &str) -> Result<MacroCall, String> {
    let text = text.trim().trim_end_matches(';').trim();
    let name_end = text.find('(').unwrap_or(text.len());
    let head = text[..name_end].trim();
    let name = ["TT_OP_", "TTI_", "TT_"]
        .iter()
        .find_map(|p| head.strip_prefix(p))
        .ok_or_else(|| format!("{path}: `{head}` is not a TT_/TTI_/TT_OP_ macro"))?;
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') || name.is_empty() {
        return Err(format!("{path}: `{head}` is not a macro name"));
    }

    // An operandless instruction is written `TTI_SFPNOP`, with no argument list.
    if name_end == text.len() {
        return Ok(MacroCall {
            name: name.to_string(),
            slots: Vec::new(),
        });
    }
    let body = text[name_end..]
        .trim()
        .strip_prefix('(')
        .and_then(|b| b.strip_suffix(')'))
        .ok_or_else(|| format!("{path}: `{name}`'s argument list is not parenthesised"))?;

    let mut slots = Vec::new();
    for arg in split_top_level(body, ',') {
        let mut terms = Vec::new();
        for part in split_top_level(&arg, '+') {
            terms.push(parse_term(path, name, &part)?);
        }
        slots.push(terms);
    }
    Ok(MacroCall {
        name: name.to_string(),
        slots,
    })
}

/// Split on a separator that is not inside parentheses.
fn split_top_level(s: &str, sep: char) -> Vec<String> {
    let mut depth = 0i32;
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                depth -= 1;
                cur.push(c);
            }
            c if c == sep && depth == 0 => {
                out.push(std::mem::take(&mut cur));
            }
            c => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn parse_term(path: &str, macro_name: &str, text: &str) -> Result<Term, String> {
    let text = strip_parens(text.trim());

    // `(… ) << k` places the term within its slot.
    let (body, shift) = match find_top_level_shift(text) {
        Some(i) => {
            let n = text[i + 2..].trim();
            let shift = n
                .parse::<u8>()
                .map_err(|_| format!("{path}: `{macro_name}` has a non-numeric shift `{n}`"))?;
            (&text[..i], shift)
        }
        None => (text, 0u8),
    };
    let body = strip_parens(body.trim());

    // `/* u4 */ Name`, `/* i12 */ (Imm12 & 0xfff)`.
    if let Some(rest) = body.strip_prefix("/*") {
        let (ty, rest) = rest
            .split_once("*/")
            .ok_or_else(|| format!("{path}: `{macro_name}` has an unterminated comment"))?;
        let ty = ty.trim();
        let (signed, width) = match ty {
            "bool" => (false, 1u8),
            _ => {
                let (signed, digits) = match ty.split_at(1) {
                    ("u", d) => (false, d),
                    ("i", d) => (true, d),
                    _ => {
                        return Err(format!(
                            "{path}: `{macro_name}` has an unknown operand type `{ty}`"
                        ))
                    }
                };
                let width = digits.parse::<u8>().map_err(|_| {
                    format!("{path}: `{macro_name}` has an unknown operand type `{ty}`")
                })?;
                (signed, width)
            }
        };
        // A signed immediate is passed masked: `(Imm12 & 0xfff)`. The mask is how
        // the macro converts it, not part of the encoding.
        let rest = strip_parens(rest.trim());
        let name = rest.split('&').next().unwrap_or(rest).trim();
        if !is_identifier(name) {
            return Err(format!(
                "{path}: `{macro_name}` names its operand `{name}`, which is not an identifier"
            ));
        }
        return Ok(Term::Named {
            name: name.to_string(),
            width,
            signed,
            shift,
        });
    }

    let value = match body.trim() {
        "false" => 0,
        "true" => 1,
        n => parse_u32(n).ok_or_else(|| {
            format!("{path}: `{macro_name}` has an argument this does not understand: `{text}`")
        })?,
    };
    Ok(Term::Literal { value, shift })
}

/// Byte index of a `<<` that is not inside parentheses.
fn find_top_level_shift(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    for i in 0..bytes.len().saturating_sub(1) {
        match bytes[i] {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'<' if depth == 0 && bytes[i + 1] == b'<' => return Some(i),
            _ => {}
        }
    }
    None
}

fn strip_parens(s: &str) -> &str {
    let mut s = s.trim();
    while let Some(inner) = s.strip_prefix('(').and_then(|i| i.strip_suffix(')')) {
        // Only if the parentheses actually match each other, so `(a) + (b)` is left
        // alone.
        let mut depth = 0i32;
        let balanced = inner.chars().all(|c| {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                _ => {}
            }
            depth >= 0
        }) && depth == 0;
        if !balanced {
            break;
        }
        s = inner.trim();
    }
    s
}

pub(super) fn is_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(super) fn parse_u32(s: &str) -> Option<u32> {
    let s = s.trim();
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) if !hex.is_empty() => u32::from_str_radix(hex, 16).ok(),
        Some(_) => None,
        None if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) => s.parse().ok(),
        None => None,
    }
}

/// Is this diagram label annotated as signed?
pub fn label_is_signed(label: &Label) -> bool {
    matches!(label, Label::Named { note: Some(n), .. } if n == "signed")
}
