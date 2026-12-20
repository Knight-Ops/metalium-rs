//! Two dummy cards attach as one device: `Mesh::new` proves both links (a payload each way, read
//! back at the other end) before any exchange, so every two-card plan needs the cables to deliver.

use burn_tt::opener::CardOpener;
use burn_tt::{TileChoice, Topology, TtConfig, TtDevice};
use tt_dummy::{DummyOpener, DummyTransport, Fixture};
use tt_kernels::session::{Session, SessionError};

fn fixture() -> Fixture {
    Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap()
}

fn attach(opener: impl CardOpener) -> Result<(), String> {
    let config = TtConfig::default().topology(Topology::TensorParallel { cards: [0, 1] });
    burn_tt::attach_with_opener(opener, TtDevice::new(0), config)
        .map(drop)
        .map_err(|e| e.to_string())
}

/// Two dummy cards that say they are cabled, with nothing between them: what each sends, the
/// other never sees.
#[derive(Clone)]
struct Apart;

impl CardOpener for Apart {
    type Transport = DummyTransport;

    fn open(&self, card: u16, tiles: TileChoice) -> Result<Session<DummyTransport>, SessionError> {
        tt_dummy::open_session(&fixture(), card, tt_firmware_images::ROLES, tiles)
    }
}

/// Attached twice by one opener: the second opening reads nothing the first sent. The control: a
/// pair that cannot hear each other is refused by the link proof.
#[test]
fn a_pair_of_dummy_cards_proves_its_links() {
    let opener = DummyOpener::new(fixture());
    for i in 0..2 {
        attach(opener.clone()).unwrap_or_else(|e| panic!("attach {i}: {e}"));
    }
    let refused = attach(Apart).expect_err("a pair with nothing between its cards attached");
    assert!(
        refused.contains("the proof did not arrive"),
        "refused for something else: {refused}"
    );
}
