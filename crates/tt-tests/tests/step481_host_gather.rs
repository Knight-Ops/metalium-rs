//! Step 481: a gather whose weights live in pinned host memory (`record::GATHER_HOST`).
//!
//! The card reads the expert id from an L1 index tile (the `READ_RUN` of the ids tensor into
//! the index slot, as `route_gathers` does) and reads that expert's tiles from host memory
//! directly into the L1 slots a GDDR gather would fill, through `HOST_READ` on NoC #0.
//!
//! The claims, for both column-block (`gate`) and row-block (`down`) modes:
//! - **The selected expert's bytes land**: for every index in the ids tile, the L1 slot holds
//!   exactly the host bytes of that expert's block, at the right tile offset.
//! - **A traced operation re-selects on replay**: a captured `GATHER_HOST` replayed after
//!   rewriting the ids tensor reads the new expert's bytes from the same captured record.
//! - **The host memory is pinned read-only** (`Transport::host_memory_read_only`), not a
//!   reserved hugepage or an outbound iATU window.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, HostWeight, Routed};
use tt_ttsim::fork_scope;

const UNITS: usize = 4;

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        // A host-resident weight block is laid row-major by tile, as an interleaved gather reads it.
        s.set_column_weights(false).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        s.set_batching(true).unwrap();
        s.set_column_weights(false).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// A zero BFP4 tensor of `[rows, cols]` tiles: geometry (and format) only, never read from GDDR.
fn geometry<T: tt_device::Transport>(s: &mut Session<T>, rows: usize, cols: usize) -> DramTensor {
    let f = s.upload(&vec![0f32; rows * cols], rows, cols).unwrap();
    let w = s.store_bfp(&f, BfpFormat::Bfp4).unwrap();
    s.free(f).unwrap();
    w
}

fn block_host_bytes(bound: usize, stride: usize) -> Vec<u8> {
    (0..bound * stride)
        .map(|i| {
            let (e, rest) = (i / stride, i % stride);
            (e.wrapping_mul(37) ^ rest.wrapping_mul(13) ^ (rest >> 8)) as u8
        })
        .collect()
}

#[test]
fn gather_host_reads_the_selected_expert_from_read_only_host_memory() {
    with_session(|s| {
        let slot = TileFormat::BFP4.slot_bytes() as usize;
        let experts = 4usize;
        let block = 2usize;
        let expert_tiles = 8usize;
        let stride = expert_tiles * slot;
        let host_len = experts * stride;
        let expected = block_host_bytes(experts, stride);

        let b_col = geometry(s, 32, experts * block * 32); // [1 tile row, bound * block tiles]
        let b_row = geometry(s, experts * block * 32, 3 * 32); // [bound * block tile rows, 3 tiles]

        for mode in [Routed::Columns, Routed::Rows] {
            let b = match mode {
                Routed::Columns => &b_col,
                Routed::Rows => &b_row,
            };
            let cols = 2usize;
            let host = s
                .host_memory_read_only(host_len, &mut |buf| {
                    buf[..host_len].copy_from_slice(&expected);
                })
                .unwrap();
            assert!(host.len() >= host_len);
            let base = host.noc_address();
            println!("{mode:?}: host memory at {base:#x}");
            assert_eq!(base % 64, 0, "host base is 64-byte aligned");
            assert_eq!(
                base >> 58,
                0,
                "pinned host memory is in the host IOMMU window"
            );

            for id in [3u32, 0, 2, 1] {
                let ids = s.upload_bits(&[id], 1, 1, Elem::I32).unwrap();
                let at = s
                    .probe_host_gather(
                        b,
                        &ids,
                        block,
                        cols,
                        mode,
                        HostWeight {
                            base,
                            stride: stride as u32,
                            experts,
                        },
                    )
                    .unwrap();
                // Wait for the mover and read the L1 slots back.
                let mut got = vec![0u8; cols * slot];
                s.probe_l1(0, at, &mut got).unwrap();
                let want = &expected[id as usize * stride..][..cols * slot];
                assert!(got == want, "{mode:?}: id {id} did not land byte for byte");
                s.free(ids).unwrap();
            }
        }
    });
}

/// One record captured once, replayed after the ids tensor is rewritten: the replay reads the
/// new expert from host memory. The capture runs once on its own (with id 3), then the ids are
/// rewritten to 2 and the replay must bring expert 2's bytes.
#[test]
fn a_traced_gather_host_reselects_on_replay() {
    with_session(|s| {
        let slot = TileFormat::BFP4.slot_bytes() as usize;
        let experts = 4usize;
        let block = 2usize;
        let stride = 8 * slot;
        let expected = block_host_bytes(experts, stride);
        let b = geometry(s, 32, experts * block * 32);
        let cols = 2usize;
        let host_len = experts * stride;
        let host = s
            .host_memory_read_only(host_len, &mut |buf| {
                buf[..host_len].copy_from_slice(&expected);
            })
            .unwrap();
        let base = host.noc_address();
        let ids = s.upload_bits(&[3], 1, 1, Elem::I32).unwrap();

        s.begin_trace().unwrap();
        let at = s
            .probe_host_gather(
                &b,
                &ids,
                block,
                cols,
                Routed::Columns,
                HostWeight {
                    base,
                    stride: stride as u32,
                    experts,
                },
            )
            .unwrap();
        let trace = s.end_trace().unwrap();

        let read_back = |s: &mut Session<_>, at: u64| -> Vec<u8> {
            let mut got = vec![0u8; cols * slot];
            s.probe_l1(0, at, &mut got).unwrap();
            got
        };
        assert!(
            read_back(s, at) == expected[3 * stride..][..cols * slot],
            "the capture's own run read expert 3"
        );

        s.write_bits(&ids, &[2]).unwrap();
        s.replay(trace).unwrap();
        let got = read_back(s, at);
        assert!(
            got == expected[2 * stride..][..cols * slot],
            "the replay selected expert 2 from the rewritten ids"
        );
        assert!(
            got != expected[3 * stride..][..cols * slot],
            "and not the expert the capture ran with"
        );
    });
}
