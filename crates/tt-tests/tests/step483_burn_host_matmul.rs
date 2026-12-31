//! Step 483: `burn_tt::matmul_routed_host` end to end on a device: A in GDAL, B's expert
//! blocks in read-only host memory, the expert chosen by the ids tensor on the card.
//! Compares with `burn_tt::matmul_routed` over the same BFP4 tiles, bit for bit, for
//! `Columns` (`gate`) and `Rows` (`down`).

use burn::tensor::{Int, Tensor, TensorData};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use burn_tt::{HostWeight, Routed, TtBackend};
use tt_isa::format::TileFormat;
use tt_models::nemochonk::packed::pack_bfp4_slots;
use tt_tests::burn_device::{with_device, Config};

const LATENT: usize = 64;
const FF: usize = 64;
const K: usize = 2;
const EXPERTS: usize = 4;
const BLOCK: usize = FF / 32;
const SLOT: usize = TileFormat::BFP4.slot_bytes() as usize;
const BLOCK_BYTES: usize = (LATENT / 32) * (FF / 32) * SLOT;

fn values(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((seed * 17 + i * 13 + (i / 7) * 5) % 9) as f32 - 4.0)
        .collect()
}

/// A read-only host buffer of `len` bytes on the test's device (the simulator's region on
/// ttsim, a real IOMMU-pinned buffer on silicon), filled before pinning.
#[cfg(not(feature = "silicon"))]
fn host_memory(len: usize, fill: &mut dyn FnMut(&mut [u8])) -> Box<dyn tt_device::HostMemory> {
    let mut host = tt_ttsim::host::SimHostMemory::new(len);
    let n = tt_device::HostMemory::len(&host);
    // SAFETY: nothing is queued on the simulated card while the host fills it.
    unsafe { tt_device::HostMemory::with_bytes(&mut host, 0..n, fill) };
    Box::new(host)
}

#[cfg(feature = "silicon")]
fn host_memory(len: usize, fill: &mut dyn FnMut(&mut [u8])) -> Box<dyn tt_device::HostMemory> {
    let kmd = tt_kmd::Kmd::open(tt_tests::backend::device_index()).unwrap();
    Box::new(kmd.pin_host_read_only(len, fill).unwrap())
}

/// Reorder an expert block's row-major tiles into column-major tile order, the
/// layout `GATHER_HOST` reads in the plan's by-column L1 order.
fn column_major(bytes: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len()];
    for r in 0..rows {
        for c in 0..cols {
            let from = (r * cols + c) * SLOT;
            let to = (c * rows + r) * SLOT;
            out[to..to + SLOT].copy_from_slice(&bytes[from..from + SLOT]);
        }
    }
    out
}

fn to_tt(v: &[f32], rows: usize, cols: usize, d: &burn_tt::TtDevice) -> Tensor<TtBackend, 2> {
    Tensor::<TtBackend, 2>::from_data(TensorData::new(v.to_vec(), [rows, cols]), d)
}

#[test]
fn burn_routed_host_matches_gddr_routed() {
    with_device(Config::default(), |d| {
        let k = K;
        let latent = LATENT;
        let ff = FF;
        // Expert blocks: gate `[latent, ff]`, down `[ff, latent]`.
        let gate: Vec<Vec<f32>> = (0..EXPERTS).map(|e| values(e + 1, latent * ff)).collect();
        let down: Vec<Vec<f32>> = (0..EXPERTS).map(|e| values(e + 100, ff * latent)).collect();
        let host_gate_len = EXPERTS * BLOCK_BYTES;
        let mut gate_bytes = vec![0u8; host_gate_len];
        let mut down_bytes = vec![0u8; host_gate_len];
        for e in 0..EXPERTS {
            let g = column_major(&pack_bfp4_slots(&gate[e], latent, ff), latent / 32, ff / 32);
            let dn = column_major(&pack_bfp4_slots(&down[e], ff, latent), ff / 32, latent / 32);
            gate_bytes[e * BLOCK_BYTES..][..g.len()].copy_from_slice(&g);
            down_bytes[e * BLOCK_BYTES..][..dn.len()].copy_from_slice(&dn);
        }
        let host_gate = host_memory(host_gate_len, &mut |buf| {
            buf[..host_gate_len].copy_from_slice(&gate_bytes);
        });
        let host_down = host_memory(host_gate_len, &mut |buf| {
            buf[..host_gate_len].copy_from_slice(&down_bytes);
        });
        let ids =
            Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(vec![0i32, 1], [1, k]), &d);
        let bits = |t: Tensor<TtBackend, 2>| -> Vec<u32> {
            t.into_data()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };

        // Columns: B is `[latent, k * ff]`, block 0 = expert 0, block 1 = expert 1.
        let a_gate = to_tt(&values(7, latent), 1, latent, &d);
        let mut b_gate = vec![0f32; latent * k * ff];
        for r in 0..latent {
            b_gate[r * k * ff..r * k * ff + ff].copy_from_slice(&gate[0][r * ff..(r + 1) * ff]);
            b_gate[r * k * ff + ff..(r + 1) * k * ff]
                .copy_from_slice(&gate[1][r * ff..(r + 1) * ff]);
        }
        let b_gate = to_tt(&b_gate, latent, k * ff, &d).with_storage(StorageFormat::Bfp4);
        let want = burn_tt::matmul_routed(&a_gate, &b_gate, &ids, [0, k], BLOCK, Routed::Columns)
            .expect("GDDR gate product");
        let got = burn_tt::matmul_routed_host(
            &a_gate,
            &b_gate,
            &ids,
            [0, k],
            BLOCK,
            Routed::Columns,
            HostWeight {
                base: host_gate.noc_address(),
                stride: BLOCK_BYTES as u32,
                experts: EXPERTS,
            },
        )
        .expect("host gate product");
        assert_eq!(
            bits(got),
            bits(want),
            "Columns: host product differs from GDDR"
        );

        // Rows: B is `[k * ff, latent]`, block 0 = expert 0, block 1 = expert 1.
        let a_down = to_tt(&values(9, k * ff), 1, k * ff, &d);
        let mut b_down = vec![0f32; k * ff * latent];
        b_down[..ff * latent].copy_from_slice(&down[0]);
        b_down[ff * latent..].copy_from_slice(&down[1]);
        let b_down = to_tt(&b_down, k * ff, latent, &d).with_storage(StorageFormat::Bfp4);
        let want = burn_tt::matmul_routed(&a_down, &b_down, &ids, [0, k], BLOCK, Routed::Rows)
            .expect("GDDR down product");
        let got = burn_tt::matmul_routed_host(
            &a_down,
            &b_down,
            &ids,
            [0, k],
            BLOCK,
            Routed::Rows,
            HostWeight {
                base: host_down.noc_address(),
                stride: BLOCK_BYTES as u32,
                experts: EXPERTS,
            },
        )
        .expect("host down product");
        assert_eq!(
            bits(got),
            bits(want),
            "Rows: host product differs from GDDR"
        );
    });
}
