//! A trace's streams stored by the card's DMA (`Session::end_trace`, trace-build.md (a)): each
//! unit's region is encoded straight into the pinned staging ring and written to GDDR by the
//! card (`tensor::host_bytes_upload_jobs`: B brings it in, NC writes it), not through the BAR.
//!
//! The claims, on four units, for a layer's forward pass (products and element-wise ops, so the
//! streams hold `PAIR_CALL`s whose sections' addresses are filled in at the store):
//! - **The same bytes:** the same capture stored through the BAR (host DMA off) and by the DMA,
//!   at the same place in GDDR, reads back byte for byte the same, every unit's region whole
//!   (stream, sections, padding and the zeros between).
//! - **A replay queued right after the store**, with no op between, runs what was stored: its
//!   output is the BAR-stored trace's replay and the eager pass, bit for bit.
//!
//! Watched failing (the simulator only, never replayed): with each region's first byte flipped
//! in the ring after it is encoded (`probe_flip_staged_store`), the readback differs in exactly
//! that byte of every region, so the bytes compared are the ones the DMA wrote, not what the
//! BAR-stored trace left at the same place.

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_kernels::trace::TraceId;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_tiles(count: usize, test: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut session);
    })
    .unwrap();
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// A layer's forward pass: matmul, add a row, relu, matmul.
fn forward<T: tt_device::Transport>(s: &mut Session<T>, w: &[DramTensor; 4]) -> DramTensor {
    let [x, w1, b1, w2] = w;
    let mm = |s: &mut Session<T>, a, b| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET,
        )
        .unwrap()
    };
    let ew = |s: &mut Session<T>, kind, a, b| {
        s.eltwise(
            Eltwise {
                scalar2: 0.0,
                kind,
                scalar: 0.0,
            },
            a,
            b,
        )
        .unwrap()
    };
    let h = mm(s, x, w1);
    let hb = ew(s, kind::ADD_ROW, &h, Some(b1));
    let r = ew(s, kind::RELU, &hb, None);
    let y = mm(s, &r, w2);
    for t in [h, hb, r] {
        s.free(t).unwrap();
    }
    y
}

type Regions = Vec<Option<tt_kernels::session::StoredRegion>>;

/// One capture of the pass, stored with host DMA `dma`, replayed at once: its id, its output
/// tensor, the replay's output, and its regions as read back.
fn stored<T: tt_device::Transport>(
    s: &mut Session<T>,
    w: &[DramTensor; 4],
    dma: bool,
) -> (TraceId, DramTensor, Vec<u32>, Regions) {
    s.set_host_dma(dma);
    s.begin_trace().unwrap();
    let y = forward(s, w);
    let id = s.end_trace().unwrap();
    s.set_host_dma(true);
    // Queued right behind the store, nothing between.
    s.replay(id).unwrap();
    let out = s
        .download(&y)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let regions = s.probe_trace_regions(id).unwrap();
    (id, y, out, regions)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_trace_stored_by_the_dma_is_the_bar_stored_trace_byte_for_byte() {
    with_tiles(4, |s| {
        let (batch, input, hidden, out) = (64, 256, 128, 64);
        let w = [
            s.upload(&values(1, batch * input), batch, input).unwrap(),
            s.upload(&values(2, input * hidden), input, hidden).unwrap(),
            s.upload(&values(3, hidden), 1, hidden).unwrap(),
            s.upload(&values(4, hidden * out), hidden, out).unwrap(),
        ];
        let eager = {
            let y = forward(s, &w);
            let v = bits(&s.download(&y).unwrap());
            s.free(y).unwrap();
            v
        };
        // A capture first, released: what a first capture decides and keeps (a product's
        // measured blocks, which move its programs in the cache) is decided before the two
        // compared, which are then the same capture (a cold first capture's programs lay
        // elsewhere, run `1796690821`).
        let (warm, y_warm, ..) = stored(s, &w, true);
        s.release_trace(warm).unwrap();
        s.free(y_warm).unwrap();
        s.sync().unwrap();
        let (bar, y_bar, out_bar, regions_bar) = stored(s, &w, false);
        assert_eq!(
            out_bar, eager,
            "the BAR-stored trace's replay is the eager pass"
        );
        let sections: usize = s.trace_sections(bar).unwrap().iter().map(Vec::len).sum();
        assert!(
            sections > 0,
            "the streams hold PAIR_CALLs whose sections are filled in"
        );
        assert!(regions_bar.iter().flatten().count() >= 2);
        s.release_trace(bar).unwrap();
        s.free(y_bar).unwrap();
        s.sync().unwrap();

        let (dma, y_dma, out_dma, regions_dma) = stored(s, &w, true);
        let at = |r: &Regions| -> Vec<Option<(u32, u64)>> {
            r.iter()
                .map(|u| u.as_ref().map(|(c, o, _)| (*c, *o)))
                .collect()
        };
        assert_eq!(
            at(&regions_dma),
            at(&regions_bar),
            "the second capture's regions are where the first's were (a precondition)"
        );
        for (u, (a, b)) in regions_bar.iter().zip(&regions_dma).enumerate() {
            if let (Some((.., a)), Some((.., b))) = (a, b) {
                let differ = (0..a.len()).filter(|&i| a[i] != b[i]).count();
                assert_eq!(
                    differ, 0,
                    "unit {u}: the DMA-stored region differs from the BAR's"
                );
            }
        }
        assert_eq!(
            out_dma, eager,
            "the DMA-stored trace's replay is the eager pass"
        );
        s.release_trace(dma).unwrap();
        s.free(y_dma).unwrap();
        s.sync().unwrap();

        #[cfg(not(feature = "silicon"))]
        {
            tt_kernels::session::probe_flip_staged_store(true);
            s.begin_trace().unwrap();
            let y = forward(s, &w);
            let flipped = s.end_trace().unwrap();
            tt_kernels::session::probe_flip_staged_store(false);
            let regions = s.probe_trace_regions(flipped).unwrap();
            assert_eq!(at(&regions), at(&regions_bar));
            for (u, (a, b)) in regions_bar.iter().zip(&regions).enumerate() {
                if let (Some((.., a)), Some((.., b))) = (a, b) {
                    let differ: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
                    assert_eq!(
                        differ,
                        [0],
                        "unit {u}: the flipped byte, and only it, differs"
                    );
                }
            }
            s.release_trace(flipped).unwrap();
            s.free(y).unwrap();
        }
    });
}
