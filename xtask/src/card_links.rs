//! `cargo xtask card-reset`'s check of the links between the two cards after it resets them.
//!
//! TT-link numbers every packet on an Ethernet link, and a receiver drops a packet whose number
//! it does not expect as a duplicate while acknowledging with the number it does expect. So one
//! card reset apart from the other (two `tt-smi -r` calls) can leave a link's two ends out of step:
//! the reset end starts again at 0, its partner still expects where they left off, and everything
//! the reset end sends is dropped and taken as delivered -- the first mesh exchange then waits
//! forever (`docs/learnings/silicon-operating-notes.md`, "Reset both cards in one call"). Both
//! cards are therefore reset in one `tt-smi -r <bdf> <bdf>` call (a retry: card 0, then card 1,
//! a call each, [`reset_calls`]), and then every end of the first two links must expect sequence
//! number 0 (RX queue 2's `LOCAL_RX_SEQ_NUM`), read with a minimal,
//! write-free open (`crates/tt-kmd/examples/link_seq.rs`, which xtask runs: xtask itself stays
//! dependency-free). A reset that leaves an end elsewhere is repeated, at most twice more, and then
//! refused by name.

/// The resets tried in all: one, and up to two more while an end is not fresh.
pub const ATTEMPTS: u32 = 3;

/// tt-smi's calls for reset `attempt` (1-based) of the cards `pci` names (card 0 first): the first
/// resets them all in one call; a retry resets them one call each, card 0 first, with nothing
/// between. Measured on cards 0 and 1 (fx-step3, 2026-12-20): one call ended with every end at 0
/// in 8 of 8 tries, the card that had been behind dropping 6-77 resends during it; two sequential
/// pairs (0, 1, 0, 1) ended at 0 with no drops in 2 of 2; a single sequential pair stalled the next
/// exchange in 3 of 3 tries in each order. So a retry after the one call is the second pair.
pub fn reset_calls(attempt: u32, pci: &[String]) -> Vec<Vec<String>> {
    let call = |fs: &[String]| {
        std::iter::once("-r".to_string())
            .chain(fs.iter().cloned())
            .collect::<Vec<_>>()
    };
    if attempt <= 1 || pci.len() < 2 {
        vec![call(pci)]
    } else {
        pci.iter().map(|f| call(std::slice::from_ref(f))).collect()
    }
}

/// One end of a link as `link_seq` read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct End {
    pub link: usize,
    pub card: usize,
    pub x: u32,
    pub y: u32,
    /// The sequence number this end expects from the other card.
    pub expects: u32,
    pub acked: u32,
    pub dropped: u32,
}

/// What `link_seq` printed: each card's PCI function, the links found up, and the four ends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Read {
    pub cards: Vec<String>,
    pub links: usize,
    pub ends: Vec<End>,
}

/// Parse `link_seq`'s output (its module comment): `card`, `links` and `end` lines; any other
/// line is refused, so a changed format cannot pass as an empty read.
pub fn parse(out: &str) -> Result<Read, String> {
    let mut r = Read::default();
    let mut links = None;
    for line in out.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let w: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| -> Result<u32, String> {
            w.get(i)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("link_seq printed {line:?}: field {i} is not a number"))
        };
        match w[0] {
            "card" if w.len() >= 3 => r.cards.push(w[2].to_string()),
            "links" if w.len() == 2 => links = Some(num(1)? as usize),
            "end" if w.len() == 8 => r.ends.push(End {
                link: num(1)? as usize,
                card: num(2)? as usize,
                x: num(3)?,
                y: num(4)?,
                expects: num(5)?,
                acked: num(6)?,
                dropped: num(7)?,
            }),
            _ => {
                return Err(format!(
                    "link_seq printed {line:?}, which is not its format"
                ))
            }
        }
    }
    r.links = links.ok_or("link_seq printed no `links` line")?;
    Ok(r)
}

/// One line of the four ends: what each expects and has dropped.
pub fn summary(r: &Read) -> String {
    if r.ends.is_empty() {
        return format!("{} links up, no ends read", r.links);
    }
    r.ends
        .iter()
        .map(|e| {
            format!(
                "link {} card {}: expects {}, dropped {}",
                e.link, e.card, e.expects, e.dropped
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// `Ok` with [`summary`] when both links are up and every one of the four ends expects 0;
/// otherwise why not, naming each end that is not.
pub fn verdict(r: &Read) -> Result<String, String> {
    if r.links < 2 {
        return Err(format!(
            "{} of the two links came up within 10 s of the reset",
            r.links
        ));
    }
    if r.ends.len() != 4 {
        return Err(format!(
            "{} ends read, not the four of two links",
            r.ends.len()
        ));
    }
    let card = |c: usize| r.cards.get(c).map_or("?", String::as_str);
    let stale: Vec<String> = r
        .ends
        .iter()
        .filter(|e| e.expects != 0)
        .map(|e| {
            format!(
                "link {}, card {} ({}, E1 at ({}, {})) expects {} from card {} (acked {}, dropped {})",
                e.link,
                e.card,
                card(e.card),
                e.x,
                e.y,
                e.expects,
                usize::from(e.card == 0),
                e.acked,
                e.dropped
            )
        })
        .collect();
    let summary = summary(r);
    if stale.is_empty() {
        Ok(summary)
    } else {
        Err(format!(
            "TT-link sequence numbers out of step: {}",
            stale.join("; ")
        ))
    }
}

/// Reset (`reset(attempt)`, 1-based) and check, up to [`ATTEMPTS`] times, until a check passes:
/// its summary and the retries it took (0: the first reset), or the last check's failure named
/// with the attempts made.
pub fn reset_until_fresh(
    mut reset: impl FnMut(u32) -> Result<(), String>,
    mut check: impl FnMut() -> Result<String, String>,
) -> Result<(String, u32), String> {
    let mut last = String::new();
    for attempt in 1..=ATTEMPTS {
        reset(attempt)?;
        match check() {
            Ok(summary) => return Ok((summary, attempt - 1)),
            Err(why) => {
                println!("card-reset: after reset {attempt} of {ATTEMPTS}: {why}");
                last = why;
            }
        }
    }
    Err(format!(
        "after {ATTEMPTS} resets of both cards (one call, then card 0 and card 1 a call each): \
         {last}. A mesh on these cards is refused at Mesh::new (its bring-up proof); look at \
         the cards (tt-smi) before another job uses them"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRESH: &str = "card 0 0000:01:00.0 /dev/tenstorrent/0
card 1 0000:02:00.0 /dev/tenstorrent/1
links 2
end 0 0 3 25 0 0 0
end 0 1 3 25 0 0 0
end 1 0 13 25 0 0 57
end 1 1 13 25 0 0 0
";

    #[test]
    fn fresh_ends_pass_with_drops_reported() {
        let r = parse(FRESH).unwrap();
        assert_eq!(r.cards, ["0000:01:00.0", "0000:02:00.0"]);
        assert_eq!(r.links, 2);
        let s = verdict(&r).unwrap();
        assert!(s.contains("link 1 card 0: expects 0, dropped 57"), "{s}");
    }

    #[test]
    fn an_end_out_of_step_is_named() {
        let r = parse(&FRESH.replace("end 1 0 13 25 0 0 57", "end 1 0 13 25 9 0 57")).unwrap();
        let why = verdict(&r).unwrap_err();
        assert!(
            why.contains(
                "link 1, card 0 (0000:01:00.0, E1 at (13, 25)) expects 9 from card 1 \
                 (acked 0, dropped 57)"
            ),
            "{why}"
        );
        assert!(!why.contains("link 0"), "{why}");
    }

    #[test]
    fn links_not_up_and_bad_output_are_refused() {
        let r =
            parse("card 0 a /dev/tenstorrent/0\ncard 1 b /dev/tenstorrent/1\nlinks 1\n").unwrap();
        assert!(verdict(&r).unwrap_err().contains("1 of the two links"));
        assert!(parse("links 2\nend 0 0 3 25 x 0 0\n").is_err());
        assert!(parse("hello\nlinks 2\n").is_err());
        assert!(parse("card 0 a /dev/tenstorrent/0\n").is_err());
    }

    #[test]
    fn the_first_reset_is_one_call_and_a_retry_is_one_call_a_card_in_order() {
        let pci = ["0000:01:00.0".to_string(), "0000:02:00.0".to_string()];
        assert_eq!(
            reset_calls(1, &pci),
            [["-r", "0000:01:00.0", "0000:02:00.0"]]
        );
        for attempt in [2, 3] {
            assert_eq!(
                reset_calls(attempt, &pci),
                [["-r", "0000:01:00.0"], ["-r", "0000:02:00.0"]]
            );
        }
        // One card's lock: that card alone, every time.
        assert_eq!(reset_calls(2, &pci[1..]), [["-r", "0000:02:00.0"]]);
    }

    #[test]
    fn resets_repeat_at_most_twice_more_then_refuse() {
        let mut resets = Vec::new();
        let mut checks = 0;
        let r = reset_until_fresh(
            |a| {
                resets.push(a);
                Ok(())
            },
            || {
                checks += 1;
                Err(format!("stale {checks}"))
            },
        );
        assert_eq!(resets, [1, 2, 3]);
        let why = r.unwrap_err();
        assert!(
            why.contains("after 3 resets") && why.contains("stale 3"),
            "{why}"
        );

        let mut resets = 0;
        let mut checks = 0;
        let r = reset_until_fresh(
            |_| {
                resets += 1;
                Ok(())
            },
            || {
                checks += 1;
                if checks == 2 {
                    Ok("fresh".into())
                } else {
                    Err("stale".into())
                }
            },
        );
        assert_eq!(r.unwrap(), ("fresh".to_string(), 1));
        assert_eq!(resets, 2);

        // A failed reset is not retried: tt-smi's own failure is reported as it is.
        let r = reset_until_fresh(|_| Err("tt-smi: exit 1".into()), || Ok("x".into()));
        assert_eq!(r.unwrap_err(), "tt-smi: exit 1");
    }
}
