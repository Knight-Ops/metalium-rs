//! The contiguous-weight probe's rewrite (`docs/guide/matmul.md`).

/// [`super::contiguous_b_reads`]: a weight stream's span moved to plain reads covers its slots
/// exactly, front to back, in one channel, each read congruent mod 64, the last shorter; and
/// what would leave the listed L1, break the congruence or misname an entry is refused.
#[test]
fn a_contiguous_weight_stream_tiles_its_slots_exactly() {
    use super::contiguous_b_reads;
    use tt_isa::dm::words;
    let (b_at, slot) = (0x2_0000u32, 2112u64);
    for (kt, cols, entry) in [
        (64u64, 2u64, 16_384u32),
        (64, 1, 2112),
        (13, 3, 65_536),
        (1, 1, 64),
    ] {
        let bytes = kt * cols * slot;
        let (ch, off) = (5u32, 0x40_0000u64);
        let reads = contiguous_b_reads(b_at, bytes, (ch, off), entry).unwrap();
        let what = format!("{kt} x {cols} slots in {entry}-byte reads");
        assert_eq!(
            reads.len() as u64,
            bytes.div_ceil(u64::from(entry)),
            "{what}"
        );
        let mut at = 0u64;
        for (i, r) in reads.iter().enumerate() {
            let want = words::Move {
                op: words::MoveOp::Read,
                channel: ch,
                port: (i % 3) as u32,
                offset: (off + at) as u32,
                l1: b_at + at as u32,
                len: (bytes - at).min(entry.into()) as u32,
            };
            assert_eq!(*r, want.encode(), "{what}: read {i}");
            assert_eq!(want.offset % 64, want.l1 % 64, "{what}: read {i} congruent");
            at += u64::from(want.len);
        }
        assert_eq!(at, bytes, "{what}: the span covered exactly");
    }
    let ok = |b_at, bytes, off, entry| contiguous_b_reads(b_at, bytes, (0, off), entry).is_ok();
    assert!(ok(b_at, 4224, 0, 2112), "the control");
    assert!(!ok(b_at, 4224, 32, 2112), "GDDR and L1 differ mod 64");
    assert!(
        !ok(b_at, 4224, 0, 100),
        "an entry not of whole 64-byte units"
    );
    assert!(!ok(b_at, 4224, 0, 0), "an empty entry");
    let listed = tt_isa::l1::LISTED;
    assert!(
        !ok(listed.base as u32 - 64, 4224, 0, 2112),
        "below the listed L1"
    );
    assert!(
        !ok((listed.end - 4160) as u32, 4224, 0, 2112),
        "past the listed L1"
    );
}

/// [`super::contiguous_b_bytes`] moves a weight stream (`B` only) and nothing else: a read
/// ahead and a plain gather stay, and a stream that would also read `A` is refused.
#[test]
fn only_a_weight_stream_is_moved_to_contiguous_reads() {
    use super::contiguous_b_bytes;
    use tt_isa::dm::record::{self, GatherFlags, GatherWord};
    let fp32 = GatherWord::new(64);
    let bf16 = fp32.with_b_format(tt_isa::tile::L1Format::Bf16).unwrap();
    let header = |word: GatherWord| record::Gather {
        op: record::GatherOp::Gather,
        word,
        a_at: 0x3_0000,
        b_at: 0x2_0000,
        i0: 0,
        rows: 1,
        j0: 4,
        cols: 3,
    };
    let stream = GatherFlags::STREAM | GatherFlags::A_RESIDENT;
    assert_eq!(
        contiguous_b_bytes(&header(bf16.with(stream))).unwrap(),
        Some((64 * 3 * 2112, 0x2_0000)),
        "BF16: 64 terms of 3 columns"
    );
    assert_eq!(
        contiguous_b_bytes(&header(fp32.with(stream))).unwrap(),
        Some((64 * 3 * super::TILE_SLOT, 0x2_0000)),
        "FP32"
    );
    let ahead = bf16.with(GatherFlags::PREFETCH | GatherFlags::A_RESIDENT);
    assert_eq!(
        contiguous_b_bytes(&header(ahead)).unwrap(),
        None,
        "a read ahead"
    );
    assert_eq!(
        contiguous_b_bytes(&header(bf16)).unwrap(),
        None,
        "a plain gather"
    );
    assert!(
        contiguous_b_bytes(&header(bf16.with(GatherFlags::STREAM))).is_err(),
        "a stream that reads `A` too"
    );
    assert!(
        contiguous_b_bytes(&header(fp32.with(stream | GatherFlags::B_TRANSPOSED))).is_err(),
        "a transposed `B`"
    );
}
