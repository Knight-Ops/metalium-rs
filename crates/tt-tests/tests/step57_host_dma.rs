//! The card moving host memory itself (`tt_isa::dm::op::HOST_READ`,
//! `HOST_WRITE`): a tile's mover reads host memory into its L1, and writes
//! its L1 into host memory, through the host-connected PCIe tile, at the NoC
//! address the transport gives (`Transport::host_memory`: memory pinned for
//! the card on silicon, a region the DMA callbacks serve on ttsim).
//!
//! The claims: every byte lands, at sizes of one request up to several and at
//! offsets into the buffer; and a move outside the PCIe tile's two windows to
//! the host, or misaligned, is refused before it reaches the mover.

use tt_device::tlb::WindowKind;
use tt_device::Transport;
use tt_isa::dm::{error, op};
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile};

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

const L1_AT: u32 = 0x2_0000;

fn entry(op: u32, host: u64, l1: u32, len: u32) -> [u32; 8] {
    [op, host as u32, (host >> 32) as u32, 0, l1, len, 0, 0]
}

#[test]
fn the_mover_reads_and_writes_host_memory() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let mut host = d.transport().host_memory(1 << 20).unwrap();
        let base = host.noc_address();
        println!("host memory at NoC address {base:#x}");
        let mut m = DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).unwrap();
        // One request, several (16 KiB each), and a short last one.
        for (k, (offset, len)) in [(0usize, 64usize), (4096, 4096), (64 << 10, 40 << 10 | 64)]
            .into_iter()
            .enumerate()
        {
            // Host -> L1.
            let data = pattern(len, k as u32 * 2 + 1);
            // SAFETY: the mover has finished every list it was given.
            unsafe { host.with_bytes(offset..offset + len, &mut |b| b.copy_from_slice(&data)) };
            d.l1_write(&w, t, u64::from(L1_AT), &vec![0u8; len])
                .unwrap();
            let n = m
                .enqueue(
                    d,
                    &w,
                    &[entry(
                        op::HOST_READ,
                        base + offset as u64,
                        L1_AT,
                        len as u32,
                    )],
                )
                .unwrap();
            m.wait_for(d, &w, n).unwrap();
            let mut back = vec![0u8; len];
            d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
            assert!(back == data, "{len} B at +{offset}: the read did not land");
            // L1 -> host.
            let data = pattern(len, k as u32 * 2 + 2);
            d.l1_write(&w, t, u64::from(L1_AT), &data).unwrap();
            // SAFETY: as above.
            unsafe { host.with_bytes(offset..offset + len, &mut |b| b.fill(0)) };
            let n = m
                .enqueue(
                    d,
                    &w,
                    &[entry(
                        op::HOST_WRITE,
                        base + offset as u64,
                        L1_AT,
                        len as u32,
                    )],
                )
                .unwrap();
            m.wait_for(d, &w, n).unwrap();
            // SAFETY: waited for above.
            unsafe {
                host.with_bytes(offset..offset + len, &mut |b| {
                    assert!(b == data, "{len} B at +{offset}: the write did not land");
                });
            };
            println!("{len} B at +{offset}: read and write landed");
        }
        // Refused on the host: the PCIe controller's DBI window, and a host
        // address not congruent with L1 mod 64.
        for (bad, code) in [
            (
                entry(op::HOST_WRITE, 0xF800_0000_0000_0000, L1_AT, 64),
                error::OP,
            ),
            (entry(op::HOST_READ, base + 16, L1_AT, 64), error::ALIGNMENT),
        ] {
            let e = m.enqueue(d, &w, &[bad]).unwrap_err();
            assert!(
                matches!(e, DmError::Invalid(e) if e.word() == code),
                "{bad:x?}: {e}"
            );
        }
        m.stop(d, &w).unwrap();
    });
}

/// Host memory pinned only for the card to read (`Transport::host_memory_read_only`):
/// the card reads it through the host IOMMU at the address the transport gives,
/// in several requests, and every byte lands. The host can still fill it.
#[test]
fn the_mover_reads_read_only_host_memory() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let len = 256 << 10;
        let data = pattern(len, 0x51);
        let host = d
            .transport()
            .host_memory_read_only(len, &mut |buf| buf[..len].copy_from_slice(&data))
            .unwrap();
        assert!(host.len() >= len, "the transport gave {} bytes", host.len());
        let base = host.noc_address();
        println!("read-only host memory at NoC address {base:#x}");
        let mut m = DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).unwrap();
        // Several requests, at an offset inside the buffer.
        let (offset, at) = (64usize, 4096u32);
        let n = m
            .enqueue(
                d,
                &w,
                &[entry(
                    op::HOST_READ,
                    base + offset as u64,
                    L1_AT + at,
                    (len - offset) as u32,
                )],
            )
            .unwrap();
        m.wait_for(d, &w, n).unwrap();
        let mut back = vec![0u8; len - offset];
        d.l1_read(&w, t, u64::from(L1_AT) + u64::from(at), &mut back)
            .unwrap();
        assert!(
            back == data[offset..],
            "the read-only host read did not land byte for byte"
        );
        m.stop(d, &w).unwrap();
    });
}

/// A read from host memory above the 4 GiB boundary (the high address word non-zero). The
/// simulated host region starts at 64 GiB; on silicon, pin read-only buffers until the
/// driver's low DMA addresses run out and one lands above 4 GiB, then read it the same way.
#[test]
fn the_mover_reads_host_memory_above_4_gib() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let len = 256 << 10;
        let offset = 64 << 10;
        let data = pattern(len, 0x77);
        let mut held = Vec::new();
        let mut found = None;
        for _ in 0..8 {
            let host = d
                .transport()
                .host_memory_read_only(1 << 30, &mut |buf| {
                    buf[offset..offset + len].copy_from_slice(&data);
                })
                .unwrap();
            let base = host.noc_address();
            held.push(host);
            if base >= 1 << 32 {
                found = Some((held.len() - 1, base));
                break;
            }
        }
        let (which, base) = found.expect("a read-only host buffer above 4 GiB");
        println!("above 4 GiB: {base:#x} (buffer {which})");
        let mut m = DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).unwrap();
        let n = m
            .enqueue(
                d,
                &w,
                &[entry(
                    op::HOST_READ,
                    base + offset as u64,
                    L1_AT,
                    len as u32,
                )],
            )
            .unwrap();
        m.wait_for(d, &w, n).unwrap();
        let mut back = vec![0u8; len];
        d.l1_read(&w, t, u64::from(L1_AT), &mut back).unwrap();
        assert!(back == data, "a host read above 4 GiB did not land");
        m.stop(d, &w).unwrap();
    });
}
