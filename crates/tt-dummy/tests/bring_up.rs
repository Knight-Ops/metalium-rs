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

/// Burn ops on a dummy device run as on a card: every op is built and queued, nothing computed.
#[test]
fn burn_ops_build_on_a_dummy_device() {
    use burn_tensor::Tensor;
    tt_dummy::register(Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap());
    let d = burn_tt::TtDevice::new(0);
    let a = Tensor::<burn_tt::TtBackend, 2>::ones([64, 128], &d);
    let b = Tensor::<burn_tt::TtBackend, 2>::ones([128, 96], &d);
    let c = a.matmul(b).exp();
    let v: Vec<f32> = c.into_data().to_vec().unwrap();
    // Garbage: what the staging buffer last held, since no card wrote the result there.
    assert_eq!(v.len(), 64 * 96);
}
