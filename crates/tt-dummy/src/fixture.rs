//! What each dummy card says about itself: the ARC telemetry a real card publishes, and the
//! Ethernet cables between the cards.
//!
//! A fixture is JSON (`fixtures/p150-dev.json` is the development one). The real cards' fixture
//! is dumped from them by `silicon_dump_dummy_fixture` (`crates/tt-tests/tests`), read only.
//!
//! ```json
//! {
//!   "source": "where the numbers came from",
//!   "cards": [
//!     { "card": 0, "tags": { "ENABLED_TENSIX_COL": 4095, "NOC_TRANSLATION": 1, "40": 1 } }
//!   ],
//!   "links": [ { "a": [0, 0], "b": [1, 0] } ]
//! }
//! ```
//!
//! `tags` maps a telemetry tag, by name (`tt_isa::arc::tag`'s) or number, to its word. `links`
//! pairs Ethernet endpoints `[card, endpoint]` (`EthTile::endpoint`) cabled to each other.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tt_isa::arc::tag;

/// The environment variable naming the fixture file.
pub const FIXTURE_ENV: &str = "TT_DUMMY_FIXTURE";

/// The development fixture, used when [`FIXTURE_ENV`] is unset.
pub const DEV_FIXTURE: &str = include_str!("../fixtures/p150-dev.json");

/// AICLK at the busy and the idle operating points, MHz, when a fixture does not say.
const AICLK_BUSY: u32 = 1350;
const AICLK_IDLE: u32 = 800;

#[derive(Clone, Debug, Deserialize)]
struct Raw {
    #[serde(default)]
    source: String,
    cards: Vec<RawCard>,
    #[serde(default)]
    links: Vec<RawLink>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawCard {
    card: u16,
    tags: BTreeMap<String, u32>,
    #[serde(default)]
    aiclk_busy: Option<u32>,
    #[serde(default)]
    aiclk_idle: Option<u32>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawLink {
    a: [u16; 2],
    b: [u16; 2],
}

/// One card's telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    pub card: u16,
    /// Every published tag and its word, ascending by tag.
    pub tags: BTreeMap<u16, u32>,
    pub aiclk_busy: u32,
    pub aiclk_idle: u32,
}

impl Card {
    /// The mask of the card's enabled Ethernet endpoints; none where the fixture does not say.
    pub(crate) fn enabled_eth(&self) -> u32 {
        self.tags.get(&tag::ENABLED_ETH).copied().unwrap_or(0)
    }
}

/// A cable between two Ethernet endpoints: `(card, endpoint)` each.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Cable {
    pub a: (u16, u8),
    pub b: (u16, u8),
}

/// Every dummy card, and the cables between them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    /// Where the numbers came from: a card dump's date and cards, or "development".
    pub source: String,
    /// The file it was read from; `None` for [`DEV_FIXTURE`].
    pub path: Option<PathBuf>,
    pub cards: Vec<Card>,
    pub cables: Vec<Cable>,
}

/// The tags a fixture may name rather than number.
const TAGS: [(&str, u16); 14] = [
    ("VCORE", tag::VCORE),
    ("AICLK", tag::AICLK),
    ("ETH_FW_VERSION", tag::ETH_FW_VERSION),
    ("DM_APP_FW_VERSION", tag::DM_APP_FW_VERSION),
    ("FLASH_BUNDLE_VERSION", tag::FLASH_BUNDLE_VERSION),
    ("CM_FW_VERSION", tag::CM_FW_VERSION),
    ("ENABLED_TENSIX_COL", tag::ENABLED_TENSIX_COL),
    ("ENABLED_ETH", tag::ENABLED_ETH),
    ("NOC_TRANSLATION", tag::NOC_TRANSLATION),
    ("GDDR_STATUS", tag::GDDR_STATUS),
    ("GDDR_SPEED", tag::GDDR_SPEED),
    ("ENABLED_GDDR", tag::ENABLED_GDDR),
    ("HARVESTING_STATE", tag::HARVESTING_STATE),
    ("TIMER_HEARTBEAT", tag::TIMER_HEARTBEAT),
];

/// The tag a fixture names: `tt_isa::arc::tag`'s name, or a number.
pub fn tag_number(name: &str) -> Option<u16> {
    match TAGS.iter().find(|(n, _)| *n == name) {
        Some((_, number)) => Some(*number),
        None => name.parse().ok(),
    }
}

/// The name [`tag_number`] reads, for a tag this workspace names.
pub fn tag_name(number: u16) -> Option<&'static str> {
    let named = TAGS.iter().find(|(_, t)| *t == number);
    named.map(|(name, _)| *name)
}

impl Fixture {
    /// Parse a fixture's JSON.
    pub fn parse(text: &str, path: Option<PathBuf>) -> Result<Self, String> {
        let raw: Raw = serde_json::from_str(text).map_err(|e| format!("fixture: {e}"))?;
        let mut cards = Vec::new();
        for c in raw.cards {
            let mut tags = BTreeMap::new();
            for (name, value) in c.tags {
                let number = tag_number(&name)
                    .ok_or_else(|| format!("fixture: card {}: unknown tag `{name}`", c.card))?;
                tags.insert(number, value);
            }
            for needed in [tag::ENABLED_TENSIX_COL, tag::NOC_TRANSLATION] {
                if !tags.contains_key(&needed) {
                    return Err(format!(
                        "fixture: card {} lacks {} (tag {needed})",
                        c.card,
                        tag_name(needed).unwrap_or("?")
                    ));
                }
            }
            let busy = c.aiclk_busy.unwrap_or(AICLK_BUSY);
            let idle = c.aiclk_idle.unwrap_or(AICLK_IDLE);
            // The card starts idle; `AICLK_GO_BUSY` raises it.
            tags.insert(tag::AICLK, idle);
            tags.entry(tag::VCORE).or_insert(750);
            cards.push(Card {
                card: c.card,
                tags,
                aiclk_busy: busy,
                aiclk_idle: idle,
            });
        }
        let cables =
            raw.links
                .iter()
                .map(|l| -> Result<Cable, String> {
                    let end = |e: [u16; 2]| -> Result<(u16, u8), String> {
                        let ep = u8::try_from(e[1]).ok().filter(|&x| x < 14).ok_or_else(|| {
                            format!("fixture: Ethernet endpoint {} of 0..14", e[1])
                        })?;
                        Ok((e[0], ep))
                    };
                    Ok(Cable {
                        a: end(l.a)?,
                        b: end(l.b)?,
                    })
                })
                .collect::<Result<_, _>>()?;
        Ok(Fixture {
            source: raw.source,
            path,
            cards,
            cables,
        })
    }

    /// Read the fixture `path` names.
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("fixture {}: {e}", path.display()))?;
        Self::parse(&text, Some(path.to_path_buf())).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The fixture [`FIXTURE_ENV`] names, or the development one.
    pub fn from_env() -> Result<Self, String> {
        match std::env::var_os(FIXTURE_ENV) {
            Some(p) => Self::read(Path::new(&p)),
            None => Self::parse(DEV_FIXTURE, None),
        }
    }

    /// Card `card`'s telemetry.
    pub fn card(&self, card: u16) -> Option<&Card> {
        self.cards.iter().find(|c| c.card == card)
    }

    /// The fixture's JSON: what [`Fixture::parse`] reads back.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        let source = serde_json::Value::from(self.source.as_str());
        out += &format!("  \"source\": {source},\n  \"cards\": [\n");
        for (i, c) in self.cards.iter().enumerate() {
            let tags: Vec<String> = c
                .tags
                .iter()
                .filter(|(t, _)| **t != tag::AICLK && **t != tag::VCORE)
                .map(|(t, v)| {
                    let name = tag_name(*t).map_or_else(|| t.to_string(), str::to_string);
                    format!("\"{name}\": {v}")
                })
                .collect();
            out += &format!(
                "    {{ \"card\": {}, \"aiclk_busy\": {}, \"aiclk_idle\": {}, \"tags\": {{ {} }} }}{}\n",
                c.card,
                c.aiclk_busy,
                c.aiclk_idle,
                tags.join(", "),
                if i + 1 < self.cards.len() { "," } else { "" }
            );
        }
        out += "  ],\n  \"links\": [\n";
        for (i, l) in self.cables.iter().enumerate() {
            out += &format!(
                "    {{ \"a\": [{}, {}], \"b\": [{}, {}] }}{}\n",
                l.a.0,
                l.a.1,
                l.b.0,
                l.b.1,
                if i + 1 < self.cables.len() { "," } else { "" }
            );
        }
        out += "  ]\n}\n";
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_development_fixture_parses_and_round_trips() {
        let f = Fixture::parse(DEV_FIXTURE, None).unwrap();
        assert_eq!(f.cards.len(), 2);
        let c = f.card(0).unwrap();
        assert_eq!(c.tags[&tag::ENABLED_TENSIX_COL], 0xfff);
        let back = Fixture::parse(&f.to_json(), None).unwrap();
        assert_eq!(back.cards, f.cards);
        assert_eq!(back.cables, f.cables);
    }

    #[test]
    fn a_source_of_any_characters_round_trips() {
        let source = "a \"quoted\" \\ path\u{7f}\u{0}\n";
        let mut f = Fixture::parse(DEV_FIXTURE, None).unwrap();
        f.source = source.into();
        let back = Fixture::parse(&f.to_json(), None).unwrap();
        assert_eq!(back.source, source);
    }

    #[test]
    fn a_card_without_its_grid_is_refused() {
        let e = Fixture::parse(
            r#"{"cards":[{"card":0,"tags":{"NOC_TRANSLATION":1}}]}"#,
            None,
        )
        .unwrap_err();
        assert!(e.contains("ENABLED_TENSIX_COL"), "{e}");
    }
}
