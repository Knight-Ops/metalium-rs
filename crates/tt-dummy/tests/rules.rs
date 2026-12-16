//! The dummy card's rules, one by one, through a `Device` as the host reaches it.

use tt_device::tlb::WindowKind;
use tt_device::Device;
use tt_dummy::{DummyTransport, Fixture};
use tt_isa::dm::{self, Mover};
use tt_isa::mailbox::{offset, role::Mailbox, status};
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tensix::{self, Core};

fn device() -> Device<DummyTransport> {
    let f = Fixture::parse(tt_dummy::fixture::DEV_FIXTURE, None).unwrap();
    tt_dummy::open_device(&f, 0).unwrap()
}

fn tile() -> NocCoord<Noc0> {
    NocCoord::new(3, 4).unwrap()
}

#[test]
fn a_poll_no_rule_answers_fails_naming_the_word() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let at = Mover::B.at(dm::SPLIT_EARLY);
    let err = (0..1_000_000)
        .find_map(|_| d.read32(&w, tile(), at).err())
        .expect("an unanswered poll fails");
    let e = err.to_string();
    assert!(
        e.contains("mover B's word SPLIT_EARLY") && e.contains("(3, 4)"),
        "{e}"
    );
    // A write between reads is progress: the count starts again.
    d.write32(&w, tile(), at, 0).unwrap();
    assert!(d.read32(&w, tile(), at).is_ok());
}

#[test]
fn a_released_mover_runs_and_finishes_what_it_is_given() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let t = tile();
    d.write32(
        &w,
        t,
        tensix::SOFT_RESET_0,
        tt_kernels::session::ALL_BABIES_HELD,
    )
    .unwrap();
    // Held: nothing answers.
    d.write32(&w, t, Mover::B.at(dm::QUEUE_HEAD), 3).unwrap();
    assert_eq!(d.read32(&w, t, Mover::B.at(dm::QUEUE_DONE)).unwrap(), 0);
    d.set_core_reset(&w, t, Core::B, false).unwrap();
    let mb = Mover::B.mailbox;
    assert_eq!(
        d.read32(&w, t, mb + offset::STATUS).unwrap(),
        status::RUNNING
    );
    assert_ne!(
        d.read32(&w, t, Mover::B.at(dm::CAPS)).unwrap() & dm::caps::VALID,
        0
    );
    // Two lists queued (slots 3 and 4), one with a credit to another tile's word.
    let other = NocCoord::<Noc0>::new(5, 6).unwrap();
    let credit_at = 0x1000u32;
    let entry = [dm::op::CREDIT, 5, 6, credit_at, 7, 0, 0, 0];
    let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
    d.l1_write(&w, t, Mover::B.list + 10 * dm::ENTRY_BYTES, &bytes)
        .unwrap();
    for (slot, first) in [(3u64, 9u32), (4, 10)] {
        d.write32(
            &w,
            t,
            Mover::B.at(dm::QUEUE_SLOTS) + slot * 4,
            dm::queue_slot(first, 1),
        )
        .unwrap();
    }
    d.write32(&w, t, Mover::B.at(dm::QUEUE_HEAD), 5).unwrap();
    assert_eq!(d.read32(&w, t, Mover::B.at(dm::QUEUE_DONE)).unwrap(), 5);
    assert_eq!(d.read32(&w, t, Mover::B.at(dm::QUEUE_ERROR)).unwrap(), 0);
    assert_eq!(d.read32(&w, other, u64::from(credit_at)).unwrap(), 7);
    // A single descriptor.
    d.write32(&w, t, Mover::B.at(dm::SEQ), 9).unwrap();
    assert_eq!(d.read32(&w, t, Mover::B.at(dm::DONE)).unwrap(), 9);
}

#[test]
fn a_role_acknowledges_its_generation_or_runs_once() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let t = tile();
    d.write32(
        &w,
        t,
        tensix::SOFT_RESET_0,
        tt_kernels::session::ALL_BABIES_HELD,
    )
    .unwrap();
    let (t0, t1) = (Mailbox::of(0), Mailbox::of(1));
    d.write32(&w, t, t0.generation(), 1).unwrap();
    d.set_core_reset(&w, t, Core::T0, false).unwrap();
    d.set_core_reset(&w, t, Core::T1, false).unwrap();
    assert_eq!(
        d.read32(&w, t, t0.ack()).unwrap(),
        1,
        "resident: acknowledged"
    );
    assert_eq!(
        d.read32(&w, t, t1.status()).unwrap(),
        status::DONE,
        "one run"
    );
    d.write32(&w, t, t0.generation(), 2).unwrap();
    assert_eq!(d.read32(&w, t, t0.ack()).unwrap(), 2);
}

#[test]
fn the_arc_answers_the_power_messages_and_refuses_others() {
    let mut d = device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let t = d.chip_telemetry(&w).unwrap();
    assert_eq!(t.tensix.tile_count(), 120);
    assert!(t.noc_translation);
    assert!(d
        .arc_message(&w, 0x99, &[], std::time::Duration::from_millis(100))
        .is_err());
}
