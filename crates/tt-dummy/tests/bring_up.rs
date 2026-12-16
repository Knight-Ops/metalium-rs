//! The dummy card brings a session up as a card does: every tile, GDDR, movers.

use tt_dummy::Fixture;
use tt_kernels::session::TileChoice;

#[test]
fn a_session_opens_on_every_tile_with_gddr() {
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    let mut s = tt_dummy::open_session(&f, 0, tt_firmware_images::ROLES, TileChoice::All).unwrap();
    assert_eq!(s.tiles().len(), 120);
    s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
        .unwrap();
}
