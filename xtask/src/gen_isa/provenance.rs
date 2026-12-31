//! Which chip a bit layout is actually evidence for.
//!
//! One page describes Wormhole, Blackhole and Quasar together, so most layouts are
//! documented for Blackhole by the same drawing as Wormhole's, and the rest by a drawing of
//! its own. Which it is comes from the page's words (`super::syntax`, "Which chip"), not
//! from a `_BH` suffix: a naming habit is a guess, and a sentence is a statement.
//!
//! A layout the documentation gives no Blackhole form of is a hypothesis here
//! (`UNVERIFIED`) until a gate says otherwise.

use std::collections::BTreeMap;

use super::syntax::{Chips, Page};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provenance {
    /// The page gives this layout for Blackhole and not for Wormhole.
    Blackhole,
    /// The page gives this layout for Wormhole and Blackhole both.
    SharedWithWormhole,
    /// The page gives this layout for Wormhole, and a different diagram for Blackhole.
    /// It must never be used on Blackhole.
    SupersededOnBlackhole { by: String },
    /// The page gives this layout for Wormhole and draws none for Blackhole.
    /// `UNVERIFIED` until silicon says otherwise.
    WormholeOnly,
    /// Not drawn by the specification: a Blackhole layout measured on ttsim or silicon,
    /// replacing a `WormholeOnly` diagram whose `moved` fields were found
    /// elsewhere. See `super::measured`.
    Measured {
        evidence: String,
        moved: Vec<String>,
        dropped: Vec<String>,
        widened: Vec<String>,
        /// The page gives Blackhole's layout in words, and they agree.
        worded: bool,
    },
}

impl Provenance {
    pub fn variant_name(&self) -> &'static str {
        match self {
            Provenance::Blackhole => "Blackhole",
            Provenance::SharedWithWormhole => "SharedWithWormhole",
            Provenance::SupersededOnBlackhole { .. } => "SupersededOnBlackhole",
            Provenance::WormholeOnly => "WormholeOnly",
            Provenance::Measured { .. } => "Measured",
        }
    }
}

/// Classify every diagram the pages draw for Wormhole or Blackhole, and name its page.
///
/// A diagram of Quasar alone is left out, and `super::load` drops it: that chip's
/// encodings share opcodes with this one's.
pub fn classify(pages: &[Page]) -> Result<BTreeMap<String, (Provenance, String)>, String> {
    let mut out = BTreeMap::new();
    for page in pages {
        // What the page draws for Blackhole alone, less further forms ("also with").
        let own: Vec<&str> = page
            .diagrams
            .iter()
            .filter(|d| d.chips.has(Chips::BLACKHOLE) && !d.chips.has(Chips::WORMHOLE) && !d.also)
            .map(|d| d.key.as_str())
            .collect();
        for d in &page.diagrams {
            let provenance = match (d.chips.has(Chips::WORMHOLE), d.chips.has(Chips::BLACKHOLE)) {
                (false, false) => continue,
                (false, true) => Provenance::Blackhole,
                (true, true) => Provenance::SharedWithWormhole,
                (true, false) => {
                    let same = format!("{}_BH", d.key);
                    match own.iter().find(|k| **k == same).or_else(|| own.first()) {
                        Some(by) => Provenance::SupersededOnBlackhole { by: by.to_string() },
                        None => Provenance::WormholeOnly,
                    }
                }
            };
            if let Some((_, other)) = out.insert(d.key.clone(), (provenance, page.path.clone())) {
                return Err(format!(
                    "`{}` is embedded twice, by {other} and {}: which one speaks for it has \
                     to be decided",
                    d.key, page.path
                ));
            }
        }
    }
    Ok(out)
}
