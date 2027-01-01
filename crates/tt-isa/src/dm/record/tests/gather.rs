use super::*;

/// Neither operand transposed, each alone, and both.
const TRANSPOSES: [GatherFlags; 4] = [
    GatherFlags::empty(),
    GatherFlags::A_TRANSPOSED,
    GatherFlags::B_TRANSPOSED,
    GatherFlags::A_TRANSPOSED.union(GatherFlags::B_TRANSPOSED),
];

/// A gather with both operands resident reads nothing, and is still a whole record: its
/// tensor references are checked as any gather's are, and a prefetch or a weight stream (whose
/// reads are `B`'s) is refused with it.
#[test]
fn a_gather_with_both_operands_resident_reads_nothing() {
    let (a, b) = (t(3, 3), t(3, 2));
    let [a0, a1] = a.encode();
    let [b0, b1] = b.encode();
    let both = GatherFlags::A_RESIDENT | GatherFlags::B_RESIDENT;
    let head = |flags| {
        [
            GATHER,
            GatherWord::new(3).with(flags).bits(),
            0x20000,
            0x60000,
            0,
            2,
            0,
            2,
        ]
    };
    let mut reads = 0;
    assert_eq!(
        expand_reads(
            &[head(both), a0, a1, b0, b1],
            |_| 0,
            |_| {
                reads += 1;
                Ok(())
            }
        ),
        Ok(())
    );
    assert_eq!(reads, 0);
    for flags in [both | GatherFlags::PREFETCH, both | GatherFlags::STREAM] {
        assert_eq!(
            expand_reads(&[head(flags), a0, a1, b0, b1], |_| 0, |_| Ok(())),
            Err(MoverError::RANGE),
            "{flags:?}"
        );
    }
    let [mut x0, x1] = a.encode();
    x0[0] = 9;
    assert_eq!(
        expand_reads(&[head(both), x0, x1, b0, b1], |_| 0, |_| Ok(())),
        Err(MoverError::RANGE),
        "a reference past eight channels is refused, read or not"
    );
}

/// The tiles `rows` from `i0` by `cols` from `j0` of a product of `kt` terms.
struct Block {
    i0: u32,
    rows: u32,
    j0: u32,
    cols: u32,
    kt: u32,
}

const BLOCK: Block = Block {
    i0: 1,
    rows: 2,
    j0: 2,
    cols: 3,
    kt: 4,
};

/// An `A` and a `B` that hold [`BLOCK`], each from the middle of a grid.
fn operands() -> (TensorRef, TensorRef) {
    let (mut a, mut b) = (t(3, 5), t(3, 7));
    (a.first, b.first) = (2, 4);
    (a, b)
}

/// The channel and offset of each entry of `rec`, all of them `op`s.
fn places(rec: &[[u32; 8]], op: u32) -> Vec<(u32, u32)> {
    let mut got = Vec::new();
    expand(rec, |e| {
        assert_eq!(e[0], op);
        got.push((e[1], e[3]));
        Ok(())
    })
    .unwrap();
    got
}

/// Every tile a gather names is the one `TensorRef::tile` gives: the
/// cursor that steps along rows agrees with dividing per tile, across a
/// channel wrap mid-row and a tensor that starts mid-grid.
#[test]
fn records_walk_rows_to_the_same_tiles_as_dividing_per_tile() {
    let (a, b) = operands();
    let ([a0, a1], [b0, b1]) = (a.encode(), b.encode());
    let Block {
        i0,
        rows,
        j0,
        cols,
        kt,
    } = BLOCK;
    for flags in TRANSPOSES {
        let head = [
            GATHER,
            GatherWord::new(kt).with(flags).bits(),
            0x2_0000,
            0x6_0000,
            i0,
            rows,
            j0,
            cols,
        ];
        let mut got = Vec::new();
        expand(&[head, a0, a1, b0, b1], |e| {
            got.push((e[1], e[3]));
            Ok(())
        })
        .unwrap();
        let mut want = Vec::new();
        for i in 0..rows {
            for kk in 0..kt {
                let (r, c) = if flags.contains(GatherFlags::A_TRANSPOSED) {
                    (kk, i0 + i)
                } else {
                    (i0 + i, kk)
                };
                want.push(a.tile(r, c).unwrap());
            }
        }
        for kk in 0..kt {
            for j in 0..cols {
                let (r, c) = if flags.contains(GatherFlags::B_TRANSPOSED) {
                    (j0 + j, kk)
                } else {
                    (kk, j0 + j)
                };
                want.push(b.tile(r, c).unwrap());
            }
        }
        assert_eq!(got, want, "{flags:?}");
    }
}

/// A scatter's tiles and a run's, as [`TensorRef::tile`] gives them, from mid-row.
#[test]
fn a_scatter_and_a_run_walk_to_the_same_tiles_as_dividing_per_tile() {
    let (a, b) = operands();
    let ([a0, a1], [b0, b1]) = (a.encode(), b.encode());
    let Block {
        i0, rows, j0, cols, ..
    } = BLOCK;
    let head = [SCATTER, 0x2_0000, TILE_SLOT as u32, i0, rows, j0, cols, 0];
    let want: Vec<_> = (0..rows)
        .flat_map(|i| (0..cols).map(move |j| (i0 + i, j0 + j)))
        .map(|(i, j)| b.tile(i, j).unwrap())
        .map(|(channel, offset)| (channel, offset + TILE_DATA as u32))
        .collect();
    assert_eq!(places(&[head, b0, b1], op::WRITE), want, "scatter");
    let head = [READ_RUN, 6, 11, 0x2_0000, 0, 0, 0, 0];
    let want: Vec<_> = (6..17).map(|n| a.tile(n / 5, n % 5).unwrap()).collect();
    assert_eq!(places(&[head, a0, a1], op::READ), want, "run");
}

/// A run over a 3-wide grid that is not the tensor's own: transposed, tile `(i, j)` is `(j, i)`, each
/// read through `READ_TRANSPOSED`; a column broadcast, tile `(i, 0)` for every `(i, j)`, through
/// `READ_BROADCAST_COL` or read as it lies.
#[test]
fn a_run_reads_a_grid_transposed_or_from_a_column() {
    let (a, _) = operands();
    let [a0, a1] = a.encode();
    let run = |flags: ReadRunFlags| [[READ_RUN, 1, 5, 0x2_0000, flags.bits(), 3, 0, 0], a0, a1];
    let want: Vec<_> = (1..6).map(|n| a.tile(n % 3, n / 3).unwrap()).collect();
    let transposed = run(ReadRunFlags::TRANSPOSED);
    assert_eq!(places(&transposed, op::READ_TRANSPOSED), want);
    let want: Vec<_> = (1..6).map(|n| a.tile(n / 3, 0).unwrap()).collect();
    for (flags, op) in [
        (ReadRunFlags::BROADCAST_COL, op::READ_BROADCAST_COL),
        (ReadRunFlags::COL_AS_IT_LIES, op::READ),
    ] {
        assert_eq!(places(&run(flags), op), want, "{flags:?}");
    }
    // Not with a broadcast or column-major order.
    for other in [
        ReadRunFlags::BROADCAST_ROW,
        ReadRunFlags::BROADCAST_COL,
        ReadRunFlags::COLUMN_MAJOR,
    ] {
        let flags = (ReadRunFlags::TRANSPOSED | other).bits();
        let head = [READ_RUN, 0, 1, 0x2_0000, flags, 3, 2, 0];
        assert!(expand(&[head, a0, a1], |_| Ok(())).is_err(), "{other:?}");
    }
    // A bit without a name is passed over.
    let reads = |flags| {
        let mut got = Vec::new();
        let head = [READ_RUN, 1, 5, 0x2_0000, flags, 3, 2, 0];
        expand(&[head, a0, a1], |e| {
            got.push(e);
            Ok(())
        })
        .map(|()| got)
    };
    assert_eq!(reads(1 << 5), reads(0));
}

/// A gather told `A`'s last tile row has `r` rows reads that row's tiles
/// from their first datum through row `r - 1` of face 1 -- where the face
/// layout puts it, at the same offset in GDDR and L1, one read a tile as a
/// whole tile is -- and everything else as whole tiles,
/// as before; `r` past 16, or with `A` transposed, is refused.
#[test]
fn a_thin_gather_reads_the_first_rows_of_a_last_tile_row() {
    let (a, b) = operands();
    let ([a0, a1], [b0, b1]) = (a.encode(), b.encode());
    let Block {
        i0,
        rows,
        j0,
        cols,
        kt,
    } = BLOCK;
    let (a_at, b_at) = (0x2_0000u32, 0x6_0000u32);
    let gather = |word: GatherWord| {
        let head = [
            GATHER,
            word.with_kt(kt).bits(),
            a_at,
            b_at,
            i0,
            rows,
            j0,
            cols,
        ];
        let mut got = Vec::new();
        expand(&[head, a0, a1, b0, b1], |e| {
            got.push(e);
            Ok(())
        })
        .map(|_| got)
    };
    let whole = gather(PLAIN).unwrap();
    for r in [1u32, 2, 15, 16] {
        for b_t in [GatherFlags::empty(), GatherFlags::B_TRANSPOSED] {
            let got = gather(flagged(b_t).with_rows(r)).unwrap();
            let whole = gather(flagged(b_t)).unwrap();
            // Row 0's `A` tiles as before, then row 1's thin, then `B` as before.
            let k = kt as usize;
            assert_eq!(got[..k], whole[..k], "r {r}");
            for kk in 0..k {
                let w = whole[k + kk];
                let e = got[k + kk];
                // From the first datum through row `r - 1` of face 1, whose
                // 16 datums start where the face layout says.
                let data = 16;
                let row = crate::dm::face_index(r as usize - 1, 16) as u32;
                let end = 16 + 4 * (row + 16);
                assert_eq!(
                    [e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]],
                    [
                        op::READ,
                        w[1],
                        w[2],
                        w[3] + data,
                        w[4] + data,
                        end - data,
                        0,
                        0
                    ],
                    "r {r}, kk {kk}"
                );
                // Congruent mod 64 at both ends, as a read must be.
                assert_eq!(e[3] % 64, e[4] % 64);
            }
            assert_eq!(got[2 * k..], whole[2 * k..], "r {r}: B unchanged");
        }
    }
    assert_eq!(gather(PLAIN).unwrap(), whole, "0 is whole tiles");
    for bad in [
        PLAIN.with_rows(17),
        PLAIN.with_rows(31),
        flagged(GatherFlags::A_TRANSPOSED).with_rows(1),
    ] {
        assert_eq!(gather(bad), Err(MoverError::RANGE), "{bad:?}");
    }
}

/// A prefetch cursor gives a resident-`A` prefetch `GATHER`'s reads in [`expand_reads`]'s
/// order, and refuses what it refuses; any other record is not its.
#[test]
fn a_prefetch_cursor_reads_what_the_expansion_does() {
    let mut cases = 0;
    for (n, ct, first) in [(1u8, 5u32, 0u32), (3, 7, 4), (8, 64, 9), (5, 1, 2)] {
        let mut b = t(n, ct);
        b.first = first;
        let a = t(2, 3);
        for (kt, cols, j0) in [(1u32, 1u32, 0u32), (4, 3, 2), (32, 2, 0), (7, 1, 0)] {
            if j0 + cols > ct {
                continue;
            }
            for word in [
                PLAIN,
                flagged(GatherFlags::A_TRANSPOSED),
                PLAIN.with_rows(5),
                flagged(UNPACKED),
                bf16_b(),
                bf16_b().with_rows(5),
                bf16_b().with(UNPACKED),
            ] {
                let word = word.with(GatherFlags::A_RESIDENT);
                let rec = |word: GatherWord| {
                    let word = word.with_kt(kt).bits();
                    let [a0, a1] = a.encode();
                    let [b0, b1] = b.encode();
                    [
                        [GATHER, word, 0x2_0000, 0x6_0000, 0, 1, j0, cols],
                        a0,
                        a1,
                        b0,
                        b1,
                    ]
                };
                let ahead = rec(word.with(GatherFlags::PREFETCH));
                let mut want = Vec::new();
                let expanded = expand_reads(
                    &ahead,
                    |_| 0,
                    |e| {
                        want.push(e);
                        Ok(())
                    },
                );
                let mut c = PrefetchCursor::new(&ahead)
                    .map(|c| c.expect("a resident-A prefetch GATHER is the cursor's"));
                let mut got = Vec::new();
                let walked = match c.as_mut() {
                    Ok(c) => loop {
                        match c.next() {
                            None => break Ok(()),
                            Some(Ok(e)) => got.push(e),
                            Some(Err(code)) => break Err(code),
                        }
                    },
                    Err(e) => Err(*e),
                };
                assert_eq!(walked, expanded, "{word:?} kt {kt} cols {cols}");
                if expanded.is_ok() {
                    assert_eq!(got, want, "{word:?} kt {kt} cols {cols}");
                }
                // Without the flag, or with `A` read, it is not the cursor's.
                assert_eq!(PrefetchCursor::new(&rec(word)), Ok(None));
                let read_a = word
                    .without(GatherFlags::A_RESIDENT | GatherFlags::A_TRANSPOSED)
                    .with(GatherFlags::PREFETCH);
                assert_eq!(PrefetchCursor::new(&rec(read_a)), Ok(None));
                cases += 1;
            }
        }
    }
    assert!(cases > 40);
    // What the expansion refuses: an empty `B`, a transposing read, a resident `B`, a weight
    // stream's cap with a prefetch's, `kt` 0.
    let empty = TensorRef::default();
    let bfp8 = PLAIN.with_b_format(crate::tile::L1Format::Bfp8).unwrap();
    for (word, b) in [
        (PLAIN, empty),
        (flagged(GatherFlags::B_TRANSPOSED), t(2, 4)),
        (flagged(GatherFlags::B_RESIDENT), t(2, 4)),
        (flagged(GatherFlags::STREAM), t(2, 4)),
        (bf16_b().with(GatherFlags::B_TRANSPOSED), t(2, 4)),
        (bfp8.with(GatherFlags::B_TRANSPOSED), t(2, 4)),
    ] {
        let ahead = word.with(GatherFlags::A_RESIDENT | GatherFlags::PREFETCH);
        let [a0, a1] = t(2, 4).encode();
        let [b0, b1] = b.encode();
        let rec = [
            [
                GATHER,
                ahead.with_kt(2).bits(),
                0x2_0000,
                0x6_0000,
                0,
                1,
                0,
                2,
            ],
            a0,
            a1,
            b0,
            b1,
        ];
        let expanded = expand_reads(&rec, |_| 0, |_| Ok(()));
        assert!(expanded.is_err(), "{word:?}");
        let walked = PrefetchCursor::new(&rec).and_then(|c| {
            let mut c = c.expect("its");
            c.next().transpose().map(|_| ())
        });
        assert_eq!(walked, expanded, "{word:?}");
    }
}

/// The entries of [`BLOCK`]'s gather of [`operands`] with `word`, `A`'s first, or its refusal.
fn gathered(word: GatherWord) -> Result<Vec<[u32; 8]>, MoverError> {
    let (a, b) = operands();
    let ([a0, a1], [b0, b1]) = (a.encode(), b.encode());
    let Block {
        i0,
        rows,
        j0,
        cols,
        kt,
    } = BLOCK;
    let word = word.with_kt(kt).bits();
    let head = [GATHER, word, 0x2_0000, 0x6_0000, i0, rows, j0, cols];
    let mut got = Vec::new();
    expand(&[head, a0, a1, b0, b1], |e| {
        got.push(e);
        Ok(())
    })
    .map(|()| got)
}

/// How many of [`gathered`]'s entries are `A`'s.
const A_ENTRIES: usize = (BLOCK.rows * BLOCK.kt) as usize;

/// A gather with `A` resident is the same gather without `A`'s entries -- whole, thin,
/// transposed and packed BF16 -- with `B`'s unchanged, and one with `B` resident the same
/// gather without `B`'s; `kt` is read past the flags.
#[test]
fn a_resident_gather_reads_only_the_other_operand() {
    let words = TRANSPOSES.map(flagged).into_iter().chain([
        PLAIN.with_rows(1),
        flagged(GatherFlags::B_TRANSPOSED).with_rows(16),
    ]);
    let (a_resident, b_resident) = (GatherFlags::A_RESIDENT, GatherFlags::B_RESIDENT);
    for word in words.clone() {
        let whole = gathered(word).unwrap();
        let resident = gathered(word.with(a_resident)).unwrap();
        assert_eq!(resident, whole[A_ENTRIES..], "{word:?}");
        assert!(resident.iter().all(|e| e[4] >= 0x6_0000), "only B's slots");
    }
    // `B` resident: `A`'s entries, unchanged, and nothing of `B`'s.
    for word in words {
        let whole = gathered(word).unwrap();
        let resident = gathered(word.with(b_resident)).unwrap();
        assert_eq!(resident, whole[..A_ENTRIES], "{word:?}");
        assert!(resident.iter().all(|e| e[4] < 0x6_0000), "only A's slots");
        assert_eq!(
            gathered(word.with(a_resident | b_resident)),
            Ok(Vec::new()),
            "{word:?}"
        );
    }
}

/// A prefetch reads what the same record reads without the flag (only the ID differs), and only as
/// plain reads: not packed BF16, not a transposing move. A weight stream does too, and is no prefetch.
#[test]
fn a_prefetch_and_a_stream_read_what_the_record_reads() {
    let (a_resident, b_resident) = (GatherFlags::A_RESIDENT, GatherFlags::B_RESIDENT);
    let (ahead, stream) = (GatherFlags::PREFETCH, GatherFlags::STREAM);
    for flags in [
        GatherFlags::empty(),
        a_resident,
        a_resident | GatherFlags::A_TRANSPOSED,
        UNPACKED,
    ] {
        assert_eq!(
            gathered(flagged(flags | ahead)),
            gathered(flagged(flags)),
            "{flags:?}"
        );
    }
    for flags in [
        a_resident | b_resident,
        b_resident,
        GatherFlags::A_TRANSPOSED,
        GatherFlags::B_TRANSPOSED,
    ] {
        assert_eq!(
            gathered(flagged(flags | ahead)),
            Err(MoverError::RANGE),
            "{flags:?}"
        );
    }
    for flags in [GatherFlags::empty(), a_resident, UNPACKED] {
        assert_eq!(
            gathered(flagged(flags | stream)),
            gathered(flagged(flags)),
            "{flags:?}"
        );
        assert_eq!(
            gathered(flagged(flags | stream | ahead)),
            Err(MoverError::RANGE),
            "{flags:?}"
        );
    }
}

/// Bits 29-31 name `B`'s format: codes past the last format are refused, and each format
/// reads `B` whole in slots of its own size.
#[test]
fn a_gather_reads_b_in_its_format() {
    for code in GATHER_FORMATS.len() as u32..8 {
        assert_eq!(
            gathered(GatherWord::from_bits(code << 29)),
            Err(MoverError::RANGE),
            "code {code}"
        );
    }
    for format in GATHER_FORMATS {
        let word = PLAIN.with_b_format(format).unwrap();
        let slot = crate::format::TileFormat::new(format).slot_bytes() as u32;
        let reads = gathered(word.with(GatherFlags::A_RESIDENT)).unwrap();
        assert!(
            !reads.is_empty() && reads.iter().all(|e| e[5] == slot),
            "{format:?}"
        );
    }
}

/// Bits 22-24 name `A`'s, alike: each format reads `A` whole in slots of its own size, one
/// after another from `a_at`, and `B` as before; codes past the last are refused, and so is
/// a packed `A` with what only an FP32 one takes (a transposed read), or only an FP32 or a
/// BF16 one (thin rows).
#[test]
fn a_gather_reads_a_in_its_format() {
    let fp32 = gathered(PLAIN).unwrap();
    for code in GATHER_FORMATS.len() as u32..8 {
        assert_eq!(
            gathered(GatherWord::from_bits(code << 22)),
            Err(MoverError::RANGE),
            "code {code}"
        );
    }
    for format in GATHER_FORMATS {
        let word = PLAIN.with_a_format(format).unwrap();
        let slot = crate::format::TileFormat::new(format).slot_bytes() as u32;
        let reads = gathered(word).unwrap();
        assert_eq!(reads[A_ENTRIES..], fp32[A_ENTRIES..], "{format:?}: B");
        for (n, e) in reads[..A_ENTRIES].iter().enumerate() {
            assert_eq!(e[5], slot, "{format:?}");
            assert_eq!(e[4], 0x2_0000 + n as u32 * slot, "{format:?}");
        }
        assert_eq!(
            gathered(word.with(GatherFlags::A_RESIDENT)).unwrap(),
            fp32[A_ENTRIES..],
            "{format:?}: resident"
        );
        if format != crate::tile::L1Format::Fp32 {
            let refused = Err(MoverError::RANGE);
            let transposed = word.with(GatherFlags::A_TRANSPOSED);
            assert_eq!(gathered(transposed), refused, "{format:?}: transposed");
            let thin = gathered(word.with_rows(3));
            if format != crate::tile::L1Format::Bf16 {
                assert_eq!(thin, refused, "{format:?}: thin");
                continue;
            }
            // The last row's tiles: face 0 and three rows of 32 bytes of face 1.
            let thin = thin.unwrap();
            let last = ((BLOCK.rows - 1) * BLOCK.kt) as usize;
            assert_eq!(thin[..last], reads[..last], "rows above the last");
            assert_eq!(thin[A_ENTRIES..], reads[A_ENTRIES..], "B");
            for (t, w) in thin[last..A_ENTRIES].iter().zip(&reads[last..]) {
                let d = TILE_DATA as u32;
                assert_eq!(
                    *t,
                    [op::READ, w[1], w[2], w[3] + d, w[4] + d, 512 + 96, 0, 0]
                );
            }
        }
    }
}

/// The word's bits, written out here: each flag and field has its own, and setting one leaves the
/// others.
#[test]
fn a_gather_word_keeps_its_flags_and_fields_apart() {
    let flags = [
        (GatherFlags::A_TRANSPOSED, 0),
        (GatherFlags::B_TRANSPOSED, 1),
        (GatherFlags::B_RESIDENT, 2),
        (GatherFlags::A_RESIDENT, 25),
        (GatherFlags::B_UNPACK_TRANSPOSE, 26),
        (GatherFlags::PREFETCH, 27),
        (GatherFlags::STREAM, 28),
    ];
    let bfp8 = crate::tile::L1Format::Bfp8;
    let fields = GatherWord::new(0x1234)
        .with_rows(16)
        .with_a_format(crate::tile::L1Format::Bf16)
        .and_then(|w| w.with_b_format(bfp8))
        .unwrap();
    let code = GATHER_FORMATS.iter().position(|&f| f == bfp8).unwrap() as u32;
    assert_eq!(fields.bits(), 16 << 3 | 0x1234 << 8 | 1 << 22 | code << 29);
    assert_eq!(fields.flags(), GatherFlags::empty());
    for (flag, bit) in flags {
        let word = fields.with(flag);
        assert_eq!(word.bits(), fields.bits() | 1 << bit, "{flag:?}");
        assert_eq!(word.flags(), flag);
        assert_eq!(word.without(flag), fields, "{flag:?}");
    }
    let every = GatherWord::from_bits(u32::MAX);
    assert_eq!((every.kt(), every.rows()), (0x3fff, 31));
    assert_eq!(every.flags(), GatherFlags::all());
    assert_eq!(
        every.with_kt(7).kt(),
        7,
        "a field is replaced, not added to"
    );
    // What says which of an operand's tiles are read, and how.
    assert_eq!(every.of_a().bits(), 1 | 0x1f << 3 | 0x3fff << 8 | 7 << 22);
    assert_eq!(
        every.of_b().bits(),
        1 << 1 | 0x3fff << 8 | 1 << 26 | 7 << 29
    );
}

/// A packed `B` is read from its own slots: each tile's whole slot from where a tensor of its format keeps it (slot
/// `t / n` of the format's bytes on channel `t % n`), into an L1 slot of its own of the same size (an FP32 `B`'s ring
/// holds fewer tiles in the same bytes), and `A`'s entries are untouched -- whole, thin, transposed, resident,
/// streamed. A transposed one is read as it lies for the kernel's unpacker to transpose
/// ([`GatherFlags::B_UNPACK_TRANSPOSE`]); read transposed by the mover, it is refused.
#[test]
fn a_packed_b_reads_its_own_slots_whole() {
    for format in &super::super::GATHER_FORMATS[1..] {
        packed_b_reads_its_own_slots(*format);
    }
}

fn packed_b_reads_its_own_slots(format: crate::tile::L1Format) {
    let slot_bytes = crate::format::TileFormat::new(format).slot_bytes() as u32;
    let (a, b) = operands();
    let ([a0, a1], [b0, b1]) = (a.encode(), b.encode());
    let Block {
        i0,
        rows,
        j0,
        cols,
        kt,
    } = BLOCK;
    let gather = |word: GatherWord| {
        let head = [
            GATHER,
            word.with_kt(kt).bits(),
            0x2_0000,
            0x6_0000,
            i0,
            rows,
            j0,
            cols,
        ];
        let mut got = Vec::new();
        expand(&[head, a0, a1, b0, b1], |e| {
            got.push(e);
            Ok(())
        })
        .map(|_| got)
    };
    let mut cases = 0;
    let ahead = GatherFlags::A_RESIDENT | GatherFlags::PREFETCH;
    for word in [
        PLAIN,
        flagged(GatherFlags::A_TRANSPOSED),
        PLAIN.with_rows(5),
        flagged(GatherFlags::A_RESIDENT),
        flagged(GatherFlags::STREAM),
        flagged(ahead),
        // Transposed by the kernel's unpacker: tile `(kk, j)` of `op(B)` is `B`'s `(j, kk)`,
        // read as it lies in its own slot.
        flagged(UNPACKED),
        flagged(ahead | UNPACKED),
    ] {
        let f32_b = gather(word).unwrap();
        let packed_b = gather(word.with_b_format(format).unwrap()).unwrap();
        assert_eq!(f32_b.len(), packed_b.len(), "{word:?}");
        let first_b = f32_b.iter().position(|e| e[4] >= 0x6_0000).unwrap();
        assert_eq!(
            packed_b[..first_b],
            f32_b[..first_b],
            "A's entries, {word:?}"
        );
        for (n, (got, was)) in packed_b[first_b..]
            .iter()
            .zip(&f32_b[first_b..])
            .enumerate()
        {
            let (kk, j) = (n as u32 / cols, n as u32 % cols);
            let tile = if word.contains(GatherFlags::B_TRANSPOSED) {
                b.first + (j0 + j) * b.ct + kk
            } else {
                b.first + kk * b.ct + j0 + j
            };
            let (slot, c) = (tile / u32::from(b.n), (tile % u32::from(b.n)) as usize);
            let want = [
                op::READ,
                u32::from(b.channels[c]),
                was[2],
                b.base[c] + slot * slot_bytes,
                0x6_0000 + (kk * cols + j) * slot_bytes,
                slot_bytes,
                0,
                0,
            ];
            assert_eq!(*got, want, "{word:?}, B tile {n}");
            assert_eq!(
                got[4] - 0x6_0000,
                (was[4] - 0x6_0000) / TILE_SLOT as u32 * slot_bytes,
                "the FP32 B's L1 slot, compacted"
            );
            cases += 1;
        }
    }
    assert!(cases > 50);
    let bad = PLAIN.with_b_format(format).unwrap();
    let bad = bad.with(GatherFlags::B_TRANSPOSED);
    assert_eq!(gather(bad), Err(MoverError::RANGE), "{bad:?}");
}

/// A `B` the unpacker transposes is read as it lies: the same tiles, to the same slots, as
/// the transposed gather, each a plain `READ` where that one is `READ_TRANSPOSED`. Refused
/// without the transpose flag, and with packed BF16.
#[test]
fn an_unpacker_transposed_b_is_read_as_it_lies() {
    let a = t(3, 5);
    let b = t(7, 4);
    let [a0, a1] = a.encode();
    let [b0, b1] = b.encode();
    let (i0, rows, j0, cols, kt) = (1u32, 2u32, 2u32, 3u32, 4u32);
    let gather = |word: GatherWord| {
        let head = [
            GATHER,
            word.with_kt(kt).bits(),
            0x2_0000,
            0x6_0000,
            i0,
            rows,
            j0,
            cols,
        ];
        let mut got = Vec::new();
        expand(&[head, a0, a1, b0, b1], |e| {
            got.push(e);
            Ok(())
        })
        .map(|_| got)
    };
    for a_flag in [GatherFlags::empty(), GatherFlags::A_TRANSPOSED] {
        let software = gather(flagged(a_flag | GatherFlags::B_TRANSPOSED)).unwrap();
        let unpacked = gather(flagged(a_flag | UNPACKED)).unwrap();
        assert_eq!(software.len(), unpacked.len());
        let mut b_reads = 0;
        for (s, u) in software.iter().zip(&unpacked) {
            if s[4] >= 0x6_0000 {
                assert_eq!(s[0], op::READ_TRANSPOSED);
                assert_eq!(u[0], op::READ);
                assert_eq!(s[1..], u[1..], "the same tile to the same slot");
                b_reads += 1;
            } else {
                assert_eq!(s, u);
            }
        }
        assert_eq!(b_reads, kt * cols);
    }
    assert_eq!(
        gather(flagged(GatherFlags::B_UNPACK_TRANSPOSE)),
        Err(MoverError::RANGE)
    );
}
