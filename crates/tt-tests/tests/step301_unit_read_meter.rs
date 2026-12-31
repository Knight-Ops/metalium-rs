//! The per-unit GDDR read meter's mechanics (`docs/guide/multi-card.md`;
//! the meter is `silicon_bench_memory::decode_unit_read_rate`, silicon only). Its timing means
//! nothing here; what ttsim checks is that what it times is what it claims to read:
//!
//! - **Its lists land.** [`UnitStream`]'s reads, every share contiguous in its channel and the units
//!   on a channel stacked, at every entry size the meter sweeps (a BFP8 tile slot, four of them, 16
//!   KiB, 64 KiB: one entry of several NoC requests) and at the caps it sweeps, pass the mover's
//!   own check and land byte for byte: the last lap of each unit's ring holds its share's last
//!   entries, from the channel and offset the layout names. Nine units, so channel 0 holds two
//!   stacked shares; one unit on each of the eight channels in turn.
//! - **The check means something** (the negative control): a ring that holds unit 0's share fails
//!   the check for unit 8's, which reads the same channel one share further on.
//! - **What the card must never be sent is refused before it is**: a list with a slot outside the
//!   arena the mover may write, by the mover's own check; the configurations the meter cannot run
//!   as one list a unit, by [`UnitStream::new`] (host tests in `tt_tests::bench`).
//!
//! ttsim completes each request before the next is issued (divergence row 72), so the caps are
//! accepted here but never bind; that they bind is the silicon meter's to show.

use tt_device::tlb::WindowKind;
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::tensix_grid;
use tt_tests::bench::{StreamRegion, UnitStream};
use tt_tests::data::pattern;
use tt_tests::harness::{in_device, tile, Dev};

/// Where the shares sit in every channel.
const BASE: u64 = 64 << 20;
/// The ring the reads land in: 256 KiB of L1, as the meter's.
const L1: u32 = 0x2_0000;
const L1_SPAN: u32 = 0x4_0000;
/// One column of a BFP8 weight at `K` = 2,048 (`o`'s), a unit's share.
const SHARE: u32 = 73_728;
const UNITS: usize = 9;

/// Whether `ring` (a unit's L1 from `L1`) holds unit `t`'s last lap of `s`, `data` each channel's
/// bytes from `BASE`.
fn lands(s: &UnitStream, t: usize, ring: &[u8], data: &[Vec<u8>]) -> bool {
    s.last().all(|i| {
        let at = (s.slot(i) - L1) as usize;
        let from = (s.offset(t, i) - BASE) as usize;
        ring[at..at + s.len as usize] == data[s.channel(t)][from..from + s.len as usize]
    })
}

fn ring(d: &mut Dev<'_>, w: &tt_device::Window, m: &DataMover<Noc0>) -> Vec<u8> {
    let mut back = vec![0u8; L1_SPAN as usize];
    d.l1_read(w, m.tile(), u64::from(L1), &mut back).unwrap();
    back
}

#[test]
fn the_unit_read_meters_lists_land_and_its_check_means_something() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let chans: Vec<_> = dram.channels().collect();
        assert_eq!(chans.len(), 8, "the layout deals over eight channels");
        let numbers: Vec<u8> = chans.iter().map(|c| c.index()).collect();
        let coords: Vec<_> = tensix_grid(d).tiles::<Noc0>().take(UNITS).collect();
        let mut movers: Vec<DataMover<Noc0>> = coords
            .iter()
            .map(|c| {
                let t = tile(d, c.x(), c.y());
                DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).unwrap()
            })
            .collect();
        let at = StreamRegion {
            base: BASE,
            l1: L1,
            l1_span: L1_SPAN,
        };
        let slot = tt_isa::format::TileFormat::BFP8.slot_bytes() as u32;
        let lens = [slot, 4 * slot, 16_384, 65_536];
        let mut configs = Vec::new();
        for &len in &lens {
            configs.push(UnitStream::new(UNITS, SHARE, len, 0, at).unwrap());
        }
        for shift in 0..8 {
            configs.push(UnitStream::new(1, SHARE, 16_384, shift, at).unwrap());
        }
        let extent = configs.iter().map(UnitStream::extent).max().unwrap();
        let data: Vec<Vec<u8>> = (0..8)
            .map(|c| pattern(extent as usize, 0x301 + c as u32))
            .collect();
        for (c, ch) in chans.iter().enumerate() {
            d.dram_write(&w4, ch.range(BASE, extent).unwrap(), &data[c])
                .unwrap();
        }
        let zero = vec![0u8; L1_SPAN as usize];
        let mut runs = 0;
        for s in &configs {
            for cap in [1u32, 2, 8] {
                for (t, m) in movers.iter_mut().enumerate().take(s.units) {
                    m.set_in_flight_cap(d, &w, cap).unwrap();
                    d.l1_write(&w, m.tile(), u64::from(L1), &zero).unwrap();
                    let reads = s.reads(t, &numbers);
                    assert_eq!(reads.len() as u32, s.entries);
                    m.check_list(&reads)
                        .unwrap_or_else(|e| panic!("{s:?} unit {t}: refused: {e:?}"));
                    m.run_list(d, &w, &reads).unwrap();
                    let back = ring(d, &w, m);
                    assert!(
                        lands(s, t, &back, &data),
                        "{} B entries, cap {cap}, channel {}: unit {t}'s share did not land",
                        s.len,
                        s.channel(t)
                    );
                    runs += 1;
                }
            }
        }
        println!(
            "{} configurations, {runs} unit runs, every share landed",
            configs.len()
        );

        // The negative control: unit 0's share in a ring fails the check for unit 8's, which reads
        // the same channel one share on (the nine-unit 16 KiB configuration, run again on unit 0:
        // the lone units ran there since).
        let s = configs[2];
        assert_eq!((s.len, s.channel(0), s.channel(8)), (16_384, 0, 0));
        movers[0].run_list(d, &w, &s.reads(0, &numbers)).unwrap();
        let back = ring(d, &w, &movers[0]);
        assert!(lands(&s, 0, &back, &data), "the control's own share");
        assert!(
            !lands(&s, 8, &back, &data),
            "a ring holding unit 0's share passed as unit 8's"
        );

        // Refused before the card: a slot past the arena the mover may write.
        let mut bad = s.reads(0, &numbers);
        bad[1][4] = 0x7FF0_0000;
        match movers[0].check_list(&bad) {
            Err(DmError::Invalid(code)) => println!("a slot outside the arena: refused, {code}"),
            other => panic!("a slot outside the arena: {other:?}"),
        }
        for m in &movers {
            m.set_in_flight_cap(d, &w, tt_isa::dm::TILE_IN_FLIGHT_CAP)
                .unwrap();
        }
        for m in movers {
            m.stop(d, &w).unwrap();
        }
    });
}
