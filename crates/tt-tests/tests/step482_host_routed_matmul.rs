//! Step 482: a routed product whose expert weights live in host memory
//! (`Session::matmul_routed_host`, `record::GATHER_HOST`).
//!
//! The product is the same schedule and the same BFP4 tiles as the GDAL ring
//! product (`Session::matmul_routed`), but `B`'s tiles are read by the card
//! from read-only host memory (`Session::host_memory_read_only`) by the expert
//! index held in L1:
//! - **Columns** (`gate`): `[1, latent] @ [latent, experts * ff]`, block `r`
//!   from expert `ids[r]`;
//! - **Rows** (`down`): `[1, k * ff] @ [k * ff, latent]` (host block `[ff,
//!   latent]` per expert), the bit-for-bit result of the GDDR product whose
//!   ring holds the same chosen experts.
//! - **A captured host product re-selects on replay**: capture with ids
//!   `[0, 1]`, rewrite the ids tensor to `[3, 1]`, replay, and both products
//!   are bit for bit the GDDR products of `[3, 1]`.

use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, HostWeight, Routed};
use tt_models::nemochonk::packed::pack_bfp4_slots;
use tt_ttsim::fork_scope;

const UNITS: usize = 4;
const LATENT: usize = 64;
const FF: usize = 64;
const K: usize = 2;
const EXPERTS: usize = 4;
const BLOCK: usize = FF / 32;
const SLOT: usize = TileFormat::BFP4.slot_bytes() as usize;
const BLOCK_TILES: usize = (LATENT / 32) * (FF / 32);
const STRIDE: usize = BLOCK_TILES * SLOT;

fn value(seed: usize, r: usize, c: usize) -> f32 {
    ((seed * 17 + r * 7 + c * 13) % 7) as f32 - 3.0
}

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn routes(ids: &DramTensor, mode: Routed) -> tt_kernels::tensor::Routes<'_> {
    tt_kernels::tensor::Routes {
        ids,
        row: 0,
        k: K,
        block: BLOCK,
        mode,
    }
}

/// Gate block expert `e`: `[LATENT, FF]` row-major.
fn gate_block(e: usize) -> Vec<f32> {
    (0..LATENT * FF).map(|i| value(e, i / FF, i % FF)).collect()
}

/// Down block expert `e`: `[FF, LATENT]` row-major.
fn down_block(e: usize) -> Vec<f32> {
    (0..FF * LATENT)
        .map(|i| value(e + 100, i / LATENT, i % LATENT))
        .collect()
}

/// GDDR ring of `k` blocks for `ids`: `B` `[LATENT, k*FF]` (Columns) or `[k*FF, LATENT]` (Rows).
fn ring<T: tt_device::Transport>(s: &mut Session<T>, ids: &[u32], mode: Routed) -> DramTensor {
    let (rows, cols) = match mode {
        Routed::Columns => (LATENT, K * FF),
        Routed::Rows => (K * FF, LATENT),
    };
    let mut values = vec![0f32; rows * cols];
    for (b, &e) in ids.iter().enumerate() {
        match mode {
            Routed::Columns => {
                let blk = gate_block(e as usize);
                for r in 0..LATENT {
                    values[r * cols + b * FF..r * cols + (b + 1) * FF]
                        .copy_from_slice(&blk[r * FF..(r + 1) * FF]);
                }
            }
            Routed::Rows => {
                let blk = down_block(e as usize);
                values[b * FF * LATENT..(b + 1) * FF * LATENT].copy_from_slice(&blk);
            }
        }
    }
    let f = s.upload(&values, rows, cols).unwrap();
    let w = s.store_bfp(&f, BfpFormat::Bfp4).unwrap();
    s.free(f).unwrap();
    w
}

fn host_segment<T: tt_device::Transport>(
    s: &mut Session<T>,
    mode: Routed,
) -> Box<dyn tt_device::HostMemory> {
    let mut bytes = Vec::with_capacity(EXPERTS * STRIDE);
    for e in 0..EXPERTS {
        match mode {
            Routed::Columns => bytes.extend(pack_bfp4_slots(&gate_block(e), LATENT, FF)),
            Routed::Rows => bytes.extend(pack_bfp4_slots(&down_block(e), FF, LATENT)),
        }
    }
    assert_eq!(bytes.len(), EXPERTS * STRIDE);
    let host = s
        .host_memory_read_only(EXPERTS * STRIDE, &mut |buf| {
            let n = bytes.len().min(buf.len());
            buf[..n].copy_from_slice(&bytes[..n]);
        })
        .unwrap();
    assert!(host.len() >= EXPERTS * STRIDE);
    host
}

/// One routed product, GDDR and host, with the same `a` and ids `ids`: the two results
/// equal, bit for bit. Returns the host result's tensor (for the trace test to hold).
fn compare<T: tt_device::Transport>(
    s: &mut Session<T>,
    mode: Routed,
    a: &DramTensor,
    ids: &DramTensor,
    ids_value: &[u32],
    host: &dyn tt_device::HostMemory,
) -> DramTensor {
    let ring = ring(s, ids_value, mode);
    // The GDDR ring holds the chosen experts in blocks 0..k, so its index is 0..k;
    // the host segment indexes them by their real expert ids.
    let oracle_ids = s
        .upload_bits(&(0u32..K as u32).collect::<Vec<_>>(), 1, K, Elem::I32)
        .unwrap();
    let want = s
        .matmul_routed(
            a,
            &ring,
            &routes(&oracle_ids, mode),
            Fidelity::HiFi4,
            Elem::F32,
        )
        .unwrap();
    let got = s
        .matmul_routed_host(
            a,
            &ring,
            &routes(ids, mode),
            Fidelity::HiFi4,
            Elem::F32,
            HostWeight {
                base: host.noc_address(),
                stride: STRIDE as u32,
                experts: EXPERTS,
            },
        )
        .unwrap();
    let want_v = s.download(&want).unwrap();
    let got_v = s.download(&got).unwrap();
    assert_eq!(
        bits(&got_v),
        bits(&want_v),
        "{mode:?}: host product differs from GDDR product"
    );
    s.free(want).unwrap();
    s.free(oracle_ids).unwrap();
    s.free(ring).unwrap();
    got
}

#[test]
fn a_routed_product_reads_its_experts_from_host_memory() {
    with_session(|s| {
        let a_gate = s
            .upload(
                &(0..LATENT)
                    .map(|i| (i % 5) as f32 - 2.0)
                    .collect::<Vec<_>>(),
                1,
                LATENT,
            )
            .unwrap();
        let a_down = s
            .upload(
                &(0..K * FF)
                    .map(|i| (i % 7) as f32 - 3.0)
                    .collect::<Vec<_>>(),
                1,
                K * FF,
            )
            .unwrap();
        let host_gate = host_segment(s, Routed::Columns);
        let host_down = host_segment(s, Routed::Rows);
        for ids_value in [[0u32, 1], [3, 0], [2, 2]] {
            let ids = s.upload_bits(&ids_value, 1, K, Elem::I32).unwrap();
            for (mode, a, host) in [
                (Routed::Columns, &a_gate, &*host_gate),
                (Routed::Rows, &a_down, &*host_down),
            ] {
                let got = compare(s, mode, a, &ids, &ids_value, host);
                s.free(got).unwrap();
            }
            s.free(ids).unwrap();
        }
        s.free(a_gate).unwrap();
        s.free(a_down).unwrap();
    });
}

/// A captured host product replays with a changed id and reads the new expert.
#[test]
fn a_traced_host_product_reselects_its_experts_on_replay() {
    with_session(|s| {
        let a_gate = s
            .upload(
                &(0..LATENT)
                    .map(|i| (i % 5) as f32 - 2.0)
                    .collect::<Vec<_>>(),
                1,
                LATENT,
            )
            .unwrap();
        let a_down = s
            .upload(
                &(0..K * FF)
                    .map(|i| (i % 7) as f32 - 3.0)
                    .collect::<Vec<_>>(),
                1,
                K * FF,
            )
            .unwrap();
        let host_gate = host_segment(s, Routed::Columns);
        let host_down = host_segment(s, Routed::Rows);
        let ids = s.upload_bits(&[0u32, 1], 1, K, Elem::I32).unwrap();
        let gate_ring = ring(s, &[0, 1], Routed::Columns);
        let down_ring = ring(s, &[0, 1], Routed::Rows);
        let weight_gate = HostWeight {
            base: host_gate.noc_address(),
            stride: STRIDE as u32,
            experts: EXPERTS,
        };
        let weight_down = HostWeight {
            base: host_down.noc_address(),
            stride: STRIDE as u32,
            experts: EXPERTS,
        };
        s.begin_trace().unwrap();
        let gate_out = s
            .matmul_routed_host(
                &a_gate,
                &gate_ring,
                &routes(&ids, Routed::Columns),
                Fidelity::HiFi4,
                Elem::F32,
                weight_gate,
            )
            .unwrap();
        let down_out = s
            .matmul_routed_host(
                &a_down,
                &down_ring,
                &routes(&ids, Routed::Rows),
                Fidelity::HiFi4,
                Elem::F32,
                weight_down,
            )
            .unwrap();
        let trace = s.end_trace().unwrap();

        // The capture's own run was ids [0, 1].
        let before_gate = s.download(&gate_out).unwrap();
        let before_down = s.download(&down_out).unwrap();
        for (mode, a, got, before) in [
            (Routed::Columns, &a_gate, &gate_out, before_gate),
            (Routed::Rows, &a_down, &down_out, before_down),
        ] {
            let r = ring(s, &[0, 1], mode);
            let want = s
                .matmul_routed(a, &r, &routes(&ids, mode), Fidelity::HiFi4, Elem::F32)
                .unwrap();
            assert_eq!(
                bits(&before),
                bits(&s.download(&want).unwrap()),
                "{mode:?}: capture run"
            );
            s.free(want).unwrap();
            s.free(r).unwrap();
            let _ = got;
        }

        // Rewrite the ids tensor and replay: the captured record reads experts [3, 1].
        s.write_bits(&ids, &[3u32, 1]).unwrap();
        s.replay(trace).unwrap();
        let after_gate = s.download(&gate_out).unwrap();
        let after_down = s.download(&down_out).unwrap();
        let oracle_ids = s.upload_bits(&[0u32, 1], 1, K, Elem::I32).unwrap();
        for (mode, a, after) in [
            (Routed::Columns, &a_gate, after_gate),
            (Routed::Rows, &a_down, after_down),
        ] {
            let r = ring(s, &[3, 1], mode);
            let want = s
                .matmul_routed(
                    a,
                    &r,
                    &routes(&oracle_ids, mode),
                    Fidelity::HiFi4,
                    Elem::F32,
                )
                .unwrap();
            assert_eq!(
                bits(&after),
                bits(&s.download(&want).unwrap()),
                "{mode:?}: replay with ids [3, 1]"
            );
            s.free(want).unwrap();
            s.free(r).unwrap();
        }
        s.free(oracle_ids).unwrap();
        s.free(gate_out).unwrap();
        s.free(down_out).unwrap();
        s.free(gate_ring).unwrap();
        s.free(down_ring).unwrap();
        s.free(ids).unwrap();
        s.free(a_gate).unwrap();
        s.free(a_down).unwrap();
    });
}
