//! An operation with its number built in, and the one that reads it from its second operand.

use super::*;

/// Both signs of: zero, subnormals, the least normals, ordinary values, what the programs compare with
/// (`2^100`, `f32::MAX`) and its neighbours, infinity, and NaNs, signalling and quiet, with payloads.
fn special() -> Vec<u32> {
    const POSITIVE: [u32; 26] = [
        0x0000_0000,
        0x0000_0001,
        0x0000_ffff,
        0x0001_0000,
        0x007f_ffff,
        0x0080_0000,
        0x0080_0001,
        0x00ff_ffff,
        0x0100_0000,
        0x3727_c5ac,
        0x3a83_126f,
        0x3f7f_ffff,
        0x3f80_0000,
        0x3f80_0001,
        0x717f_ffff,
        0x7180_0000,
        0x7180_0001,
        0x7e80_0000,
        0x7f00_0000,
        0x7f7f_ffff,
        0x7f80_0000,
        0x7f80_0001,
        0x7fa0_1234,
        0x7fc0_0000,
        0x7fc0_beef,
        0x7fff_ffff,
    ];
    let negative = POSITIVE.map(|v| v | 0x8000_0000);
    [POSITIVE, negative].concat()
}

/// Every operation that [`with_number_read`] names a reading one for computes the same bits in both
/// forms: for each special number, over a tile of the special values and ordinary ones, whole and
/// limited to a few rows, its result rounded to BF16 or not. The control: read another number (the next
/// one up), and some datum differs.
#[test]
fn a_number_read_is_the_number_built_in() {
    let mut a = special();
    a.extend(tile(11));
    a.truncate(1024);
    let run = |kind, number: u32, read: Option<u32>, rows, quantized| {
        let scalars = [f32::from_bits(number), 0.0];
        let (_, math) =
            code_for_rows_as(kind, scalars, Broadcast::None, rows, quantized).expect("a program");
        let mut v = Vector::new();
        v.put_tile(A_ROW as usize, &a);
        if let Some(n) = read {
            v.put_tile(B_ROW as usize, &[n; 1024]);
        }
        v.run(&math.expand()).unwrap();
        // The rows past the limit are whatever `Dst` held.
        let t = v.tile(OUT_ROW as usize);
        let computed = (0..rows as usize).flat_map(|r| (0..32).map(move |c| (r, c)));
        computed
            .map(|(r, c)| t[tt_isa::dm::face_index(r, c)])
            .collect::<Vec<_>>()
    };
    let covered = SfpuOp::ALL
        .iter()
        .filter_map(|op| Some((op.number(), with_number_read(op.number())?)));
    let covered: Vec<_> = covered.collect();
    assert_eq!(
        covered,
        [
            (kind::MUL_SCALAR, kind::MUL),
            (kind::ADD_SCALAR, kind::ADD),
            (kind_sfpu::DIV_SCALAR, kind_sfpu::DIV),
        ]
    );
    for (built_in, reads) in covered {
        let mut told_apart = 0;
        for number in special() {
            for (rows, quantized) in [(32, false), (32, true), (3, false), (20, false)] {
                let what = format!("{built_in:#x} by {number:#010x}, {rows} rows, {quantized}");
                let want = run(built_in, number, None, rows, quantized);
                assert!(
                    run(reads, 0, Some(number), rows, quantized) == want,
                    "{what}"
                );
                let next = f32::from_bits(number).next_up().to_bits();
                told_apart += usize::from(run(reads, 0, Some(next), rows, quantized) != want);
            }
        }
        assert!(told_apart > 40, "{built_in:#x}: {told_apart} told apart");
    }
}
