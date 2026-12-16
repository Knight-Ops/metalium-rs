//! The dummy cards' fixture (`tt-dummy`), dumped from the real cards, **read-only**: each card's
//! ARC telemetry table (every tag it publishes: the Tensix columns, NoC translation, GDDR and
//! Ethernet) and the Ethernet cables between cards 0 and 1, as `tt_kernels::link::discover`
//! pairs them from base firmware's link state.
//!
//! It reads the ARC's CSM and the Ethernet tiles' `BOOT_RESULTS`, nothing else: no Tensix tile is
//! touched, no ARC message sent (the device is opened with `PowerPolicy::Manual`, so not even the
//! busy operating point), nothing written. Each card's session lock is held while it reads, so a
//! card another process computes on is refused rather than read under it.
//!
//! Writes `TT_DUMMY_FIXTURE_OUT` (default `target/plan/fixtures/cards-<seconds>.json`), which
//! `cargo xtask plan --fixture <file>` (or `TT_DUMMY_FIXTURE`) reads:
//!
//! ```text
//! cargo xtask silicon --release --device all --include-ignored --filter silicon_dump_dummy_fixture
//! ```

#![cfg(feature = "silicon")]

use tt_device::telemetry::TelemetryTable;
use tt_device::tlb::WindowKind;
use tt_device::{Device, PowerPolicy};
use tt_dummy::fixture::{Cable, Card, Fixture};
use tt_tests::harness::assert_on_silicon;

/// The tags whose words change while a card runs, and which a dummy derives itself.
const DYNAMIC: [u16; 3] = [
    tt_isa::arc::tag::AICLK,
    tt_isa::arc::tag::VCORE,
    tt_isa::arc::tag::TIMER_HEARTBEAT,
];

fn open(card: u16) -> (tt_kmd::Kmd, Device<tt_kmd::Kmd>) {
    // The lock lives on its own descriptor, held while the card is read.
    let lock = tt_kmd::Kmd::open(card).unwrap();
    assert!(
        lock.lock_card().unwrap(),
        "card {card} is held by another session: not read under it"
    );
    let dev =
        Device::open_with_power(tt_kmd::Kmd::open(card).unwrap(), PowerPolicy::Manual).unwrap();
    (lock, dev)
}

#[test]
#[ignore = "dumps the dummy fixture from the cards, read-only: cargo xtask silicon --release --device all --include-ignored --filter silicon_dump_dummy_fixture"]
fn dump_the_cards_telemetry_and_cables() {
    assert_on_silicon();
    let cards: Vec<u16> = tt_kmd::Kmd::enumerate().unwrap();
    assert!(!cards.is_empty(), "no card to read");
    let mut opened: Vec<(tt_kmd::Kmd, Device<tt_kmd::Kmd>)> =
        cards.iter().map(|&c| open(c)).collect();
    let mut fixture = Fixture {
        source: String::new(),
        path: None,
        cards: Vec::new(),
        cables: Vec::new(),
    };
    for (&card, (_, d)) in cards.iter().zip(&mut opened) {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let table = TelemetryTable::read(d, &w).unwrap();
        let mut tags = std::collections::BTreeMap::new();
        for tag in table.tags().collect::<Vec<_>>() {
            let v = table.read_tag(d, &w, tag).unwrap().unwrap();
            println!("card {card}: tag {tag} = {v:#010x}");
            if !DYNAMIC.contains(&tag) {
                tags.insert(tag, v);
            }
        }
        let t = d.chip_telemetry(&w).unwrap();
        println!("card {card}: {t}");
        fixture.cards.push(Card {
            card,
            tags,
            aiclk_busy: 1350,
            aiclk_idle: 800,
        });
    }
    if opened.len() >= 2 {
        let (first, rest) = opened.split_at_mut(1);
        let (da, db) = (&mut first[0].1, &mut rest[0].1);
        let (wa, wb) = (
            da.alloc_window(WindowKind::TwoMib).unwrap(),
            db.alloc_window(WindowKind::TwoMib).unwrap(),
        );
        let (ga, gb) = (
            da.ethernet_grid(&wa).unwrap(),
            db.ethernet_grid(&wb).unwrap(),
        );
        let links = tt_kernels::link::discover(da, &wa, &ga, db, &wb, &gb).unwrap();
        let endpoint = |x: u8| {
            tt_isa::eth::ENDPOINT_X
                .iter()
                .position(|&e| e == x)
                .unwrap() as u8
        };
        for l in &links {
            println!(
                "cable: card {} E{} (X {}) <-> card {} E{} (X {})",
                cards[0],
                endpoint(l.a.x()),
                l.a.x(),
                cards[1],
                endpoint(l.b.x()),
                l.b.x()
            );
            fixture.cables.push(Cable {
                a: (cards[0], endpoint(l.a.x())),
                b: (cards[1], endpoint(l.b.x())),
            });
        }
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    fixture.source = format!(
        "dumped from cards {cards:?} by silicon_dump_dummy_fixture at Unix time {secs} (git {})",
        tt_tests::bench::git_sha()
    );
    let out = std::env::var_os("TT_DUMMY_FIXTURE_OUT").map_or_else(
        || {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/plan/fixtures")
                .join(format!("cards-{secs}.json"))
        },
        std::path::PathBuf::from,
    );
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).unwrap();
    }
    let json = fixture.to_json();
    // What the dummy reads must be what was dumped.
    let back = Fixture::parse(&json, None).unwrap();
    assert_eq!(back.cables, fixture.cables);
    std::fs::write(&out, json).unwrap();
    println!("fixture written to {}", out.display());
}
