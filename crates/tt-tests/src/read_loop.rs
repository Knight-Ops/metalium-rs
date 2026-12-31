//! The host side of `read_loop_b`'s table loop (`tt_isa::noc::read_loop::mode::TABLE_LOOP`): the
//! image issues a table of requests over and over with no check of its own, so every request is
//! made here, by the typed encoder (`DramMove::new`), which refuses a bad one before it reaches a
//! card. Shared by the simulator gate (`step386_read_loop_table`) and the card's measurement
//! (`silicon_probe_read_cost`), so what runs on a card is what the gate ran.

use std::time::{Duration, Instant};

use tt_device::{Transport, Window};
use tt_isa::dram::Dram;
use tt_isa::mailbox::{self, status as mbox};
use tt_isa::noc::niu::{DramMove, DramRequest, Niu, TxnId};
use tt_isa::noc::read_loop::{self as rl, mode};
use tt_isa::noc::{Noc0, NocCoord};

use crate::harness::Dev;

/// The mover's own transaction ID for B (`TXN` in mover.rs).
const TXN: u8 = 2;
const POLL_CYCLES: u32 = 100;

/// One request: `len` bytes at `offset` of channel `channel` into L1 at `to`, through B's
/// endpoint for port `port`.
pub fn request(
    dram: &Dram,
    tile: NocCoord<Noc0>,
    channel: u8,
    port: u8,
    offset: u64,
    to: u32,
    len: u32,
) -> DramRequest {
    let ch = dram.channel(channel).expect("a channel the chip has");
    let range = ch
        .range(offset, u64::from(len))
        .expect("inside the channel");
    let me = (tile.x(), tile.y());
    let mv = DramMove::new(
        range,
        ch.port_for(Niu::Noc0, port),
        to,
        false,
        me,
        TxnId::new(TXN).expect("a transaction id"),
        Niu::Noc0,
    )
    .unwrap_or_else(|e| panic!("a request the encoder refuses: {e:?}"));
    let mut words = mv.words();
    let first = words.next().expect("the move's request");
    assert!(words.next().is_none(), "one request a read");
    first
}

/// What one tile runs: its requests, the L1 window they fill and the image checks, and how often.
pub struct Run<'a> {
    pub requests: &'a [DramRequest],
    pub window: std::ops::Range<u32>,
    pub passes: u32,
    pub reps: u32,
    pub cap: u32,
}

fn words(r: &DramRequest) -> [u32; 7] {
    [r.targ, r.targ_hi, r.ret, r.ret_hi, r.tag, r.ctrl, r.len]
}

/// Write `run` to `tile` and start the image, which then waits for [`go`].
pub fn load(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>, run: &Run<'_>) {
    assert!(!run.requests.is_empty() && run.requests.len() <= rl::TABLE_MAX as usize);
    for r in run.requests {
        assert!(
            run.window.start <= r.ret && r.ret + r.len <= run.window.end,
            "a read outside the window"
        );
    }
    let table: Vec<u8> = run
        .requests
        .iter()
        .flat_map(|r| words(r).into_iter().chain([0]))
        .flat_map(u32::to_le_bytes)
        .collect();
    d.l1_write(w, tile, rl::TABLE, &table)
        .expect("a write to the tile's L1");
    for (at, v) in [
        (rl::SEQ, 0),
        (rl::DONE, 0),
        (rl::MODE, mode::TABLE_LOOP),
        (rl::COUNT, run.requests.len() as u32),
        (rl::PASSES, run.passes),
        (rl::CAP, run.cap),
        (rl::TXN, u32::from(TXN)),
        (rl::RET_END, run.window.end),
        (rl::REPS, run.reps),
    ] {
        d.write32(w, tile, at, v).expect("a write to the tile's L1");
    }
    for (k, v) in words(&run.requests[0]).into_iter().enumerate() {
        d.write32(w, tile, rl::REQUEST + 4 * k as u64, v)
            .expect("a write to the tile's L1");
    }
    // The window the image sums and refills starts at the request block's return address.
    d.write32(w, tile, rl::REQUEST + 8, run.window.start)
        .expect("a write to the tile's L1");
    d.write32(w, tile, mailbox::STATUS, 0)
        .expect("a write to the tile's L1");
    let (core, image, at) = tt_firmware_images::READ_LOOP_B;
    d.load_and_start(w, tile, core, image, at)
        .expect("the image starts");
    d.wait_for_status(w, tile, 1_000_000, |s| s == mbox::RUNNING)
        .expect("a read of the tile's status")
        .expect("the probe did not start");
}

/// Start run `seq` (1, then up) of what is loaded: each lands the window afresh, its first repetition
/// untimed.
pub fn go(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>, seq: u32) {
    d.write32(w, tile, rl::SEQ, seq)
        .expect("a write to the tile's L1");
}

/// Change how many passes a repetition makes, between runs.
pub fn set_passes(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>, passes: u32) {
    d.write32(w, tile, rl::PASSES, passes)
        .expect("a write to the tile's L1");
}

/// Whether `tile` has finished run `seq`.
pub fn finished(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>, seq: u32) -> bool {
    d.read32(w, tile, rl::DONE)
        .expect("a read of the tile's L1")
        == seq
}

/// Wait for `tile` to finish run `seq`; `Err` with the image's result if it refused the run.
pub fn wait(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>, seq: u32) -> Result<(), u32> {
    let (t0, mut polls) = (Instant::now(), 0u32);
    let simulated = d.transport().is_simulated();
    while !finished(d, w, tile, seq) {
        if d.read32(w, tile, mailbox::STATUS)
            .expect("a read of the tile's L1")
            == mbox::DONE
        {
            return Err(d
                .read32(w, tile, mailbox::RESULT)
                .expect("a read of the tile's L1"));
        }
        polls += 1;
        let late = match simulated {
            true => polls > 1_000_000,
            false => t0.elapsed() > Duration::from_secs(60),
        };
        assert!(!late, "the probe on {tile:?} did not finish");
        d.tick(POLL_CYCLES);
    }
    Ok(())
}

/// Each repetition's cycles and window sum, of the run that has finished.
pub fn repetitions(
    d: &mut Dev<'_>,
    w: &Window,
    tile: NocCoord<Noc0>,
    reps: u32,
) -> Vec<(u32, u32)> {
    (0..u64::from(reps))
        .map(|r| {
            (
                d.read32(w, tile, rl::CYCLES + 4 * r)
                    .expect("a read of the tile's L1"),
                d.read32(w, tile, rl::CHECKS + 4 * r)
                    .expect("a read of the tile's L1"),
            )
        })
        .collect()
}

/// Hold `tile`'s core: nothing more runs until the next [`load`].
pub fn hold(d: &mut Dev<'_>, w: &Window, tile: NocCoord<Noc0>) {
    d.set_core_reset(w, tile, tt_firmware_images::READ_LOOP_B.0, true)
        .expect("the core goes into reset");
}

/// The image's checksum of a window: the wrapping sum of its words.
pub fn sum(bytes: &[u8]) -> u32 {
    bytes.chunks_exact(4).fold(0u32, |a, c| {
        a.wrapping_add(u32::from_le_bytes(c.try_into().expect("four bytes a word")))
    })
}

/// A window of `len` bytes as the image refills it between repetitions.
pub fn poisoned(len: usize) -> Vec<u8> {
    rl::POISON.to_le_bytes().repeat(len / 4)
}
