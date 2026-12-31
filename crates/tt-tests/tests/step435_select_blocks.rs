//! Blocks of a table's rows chosen by ids on the card (`Session::select_row_blocks`, B's
//! `SELECT_ROWS` with `record::SelectRowsWord::with_block`): a sparse attention's key groups out of a cache.
//!
//! The claims: for blocks of 1, 2, 4, 8 and 16 rows of BF16, F32 and I32 tables, one tile column and
//! several, repeated ids and the last block, over more ids than one index tile holds and a last tile
//! row that is part full, on one unit and on four, the result is the host's gather, bit for bit, its
//! padding claim the table's; an id past the table's whole blocks is refused.
//!
//! Negative control: the same ids taken as blocks one id further on give another result.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        let index = tt_tests::backend::device_index();
        let mut s = Session::open_card(index, tt_firmware_images::ROLES, tiles).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap();
}

/// Row `r`, column `c`'s datum: distinct bits in every place, none a NaN.
fn datum(elem: Elem, r: usize, c: usize) -> u32 {
    let i = (r * 131 + c) as u32;
    match elem {
        // What a BF16 holds: the low half zero.
        Elem::BF16 => (0x3f80 + i % 0x4000) << 16,
        _ => 0x3f80_0000 + i,
    }
}

fn check(tiles: TileChoice) {
    open(tiles, |s| {
        for (elem, rows, cols) in [
            (Elem::BF16, 416, 96),
            (Elem::F32, 416, 40),
            (Elem::I32, 100, 32),
        ] {
            let bits: Vec<u32> = (0..rows)
                .flat_map(|r| (0..cols).map(move |c| datum(elem, r, c)))
                .collect();
            let table = if elem == Elem::BF16 {
                let high: Vec<u16> = bits.iter().map(|b| (b >> 16) as u16).collect();
                DramTensor::from_bf16(s.upload_bf16(&high, rows, cols).unwrap(), Pad::Zero)
            } else {
                s.upload_bits(&bits, rows, cols, elem).unwrap()
            };
            for block in [1usize, 2, 4, 8, 16] {
                let bound = rows / block;
                let mut ids: Vec<usize> = (0..37).map(|i| (i * 7 + 3) % bound).collect();
                ids[5] = bound - 1;
                ids[6] = 0;
                let want = |shift: usize| -> Vec<u32> {
                    ids.iter()
                        .map(|i| (i + shift) % bound * block)
                        .flat_map(|first| first..first + block)
                        .flat_map(|r| (0..cols).map(move |c| datum(elem, r, c)))
                        .collect()
                };
                let words: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                let at = s.upload_bits(&words, 1, ids.len(), Elem::I32).unwrap();
                let out = s.select_row_blocks(&table, &at, block).unwrap();
                assert_eq!((out.rows, out.cols), (ids.len() * block, cols));
                assert_eq!((out.elem, out.pad()), (elem, table.pad()));
                let got = if elem == Elem::BF16 {
                    let high = s.download_bf16(&out.as_bf16().unwrap()).unwrap();
                    high.iter().map(|&h| u32::from(h) << 16).collect()
                } else {
                    s.download_bits(&out).unwrap()
                };
                assert!(got == want(0), "{elem:?}, blocks of {block}");
                assert!(got != want(1), "the control");
                for t in [at, out] {
                    s.free(t).unwrap();
                }
            }
            s.free(table).unwrap();
        }
    });
}

#[test]
fn each_id_s_rows_are_the_host_s_gather_on_one_unit() {
    check(TileChoice::First);
}

#[test]
fn each_id_s_rows_are_the_host_s_gather_on_four_units() {
    check(TileChoice::Count(4));
}

/// 100 rows are 25 whole blocks of four: id 25 is refused by the mover, 24 is the last.
#[test]
fn an_id_past_the_whole_blocks_is_refused() {
    for (id, fine) in [(24u32, true), (25, false)] {
        open(TileChoice::First, |s| {
            let table = s.upload_bits(&[1; 3200], 100, 32, Elem::I32).unwrap();
            let at = s.upload_bits(&[0, id], 1, 2, Elem::I32).unwrap();
            let got = s
                .select_row_blocks(&table, &at, 4)
                .and_then(|out| s.download_bits(&out));
            assert_eq!(got.is_ok(), fine, "{id}");
        });
    }
}

/// Through Burn (`burn_tt::select_blocks`), eagerly and in `Tt`'s fusion stream, of an F32 and a BF16
/// table: the rows `select` gives one by one.
#[test]
fn burn_s_op_is_the_select_of_the_blocks_rows() {
    use burn::tensor::{backend::Backend, DType, Int, Tensor, TensorData};
    fn run<B: Backend>(d: &B::Device, dtype: DType) -> [Vec<f32>; 2] {
        // Uploaded in its dtype: ttsim refuses the pack a cast to BF16 ends in.
        let flat: Vec<f32> = (0..416 * 96).map(|i| (i % 251) as f32).collect();
        let flat = TensorData::new(flat, [416, 96]).convert_dtype(dtype);
        let table = Tensor::<B, 2>::from_data(flat, (d, dtype));
        let ids = TensorData::new((0..40).map(|i| i * 7 % 104).collect::<Vec<i32>>(), [40]);
        let ids = Tensor::<B, 1, Int>::from_data(ids, d);
        let blocks = burn_tt::select_blocks(&table, &ids, 4).expect("blocks the card takes");
        assert_eq!((blocks.dims(), blocks.dtype()), ([160, 96], dtype));
        let rows = table.select(0, burn_tt::block_rows(ids, 4));
        [blocks, rows].map(|t| t.cast(DType::F32).into_data().to_vec().unwrap())
    }
    tt_tests::burn_device::with_device(Default::default(), |d| {
        for dtype in [DType::F32, DType::BF16] {
            for [blocks, rows] in [
                run::<burn_tt::TtBackend>(&d, dtype),
                run::<burn_tt::Tt>(&d, dtype),
            ] {
                assert!(blocks == rows, "{dtype:?}");
                // Block 7's first row, a value the host knows.
                assert_eq!(blocks[4 * 96], ((7 * 4 * 96) % 251) as f32);
            }
        }
    });
}

/// `copies` calls' traced replays: the fastest of nine synced ones, us. Not the median: some replays
/// of any short trace, plain sums' too, take 2 to 3 ms more, often every other one (`1798042740`).
fn traced_us<T: tt_device::Transport>(
    s: &mut Session<T>,
    copies: usize,
    call: &mut dyn FnMut(&mut Session<T>) -> DramTensor,
) -> f64 {
    s.begin_trace().unwrap();
    let outs: Vec<_> = (0..copies).map(|_| call(s)).collect();
    let id = s.end_trace().unwrap();
    let us: Vec<f64> = (0..12)
        .map(|_| {
            let start = std::time::Instant::now();
            s.replay(id).unwrap();
            s.sync().unwrap();
            start.elapsed().as_secs_f64() * 1e6
        })
        .skip(3)
        .collect();
    s.release_trace(id).unwrap();
    for t in outs {
        s.free(t).unwrap();
    }
    us.into_iter().fold(f64::INFINITY, f64::min)
}

/// 520 blocks of four rows out of a BF16 table 512 wide, us, by the table's length (a key/value
/// cache's layer), and the same rows chosen one by one: eight calls in a trace against four.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "a timing: the simulator's clock says nothing"
)]
fn how_long_a_gather_takes() {
    open(TileChoice::Count(110), |s| {
        for rows in [8192usize, 131_072] {
            let bits: Vec<u16> = (0..rows * 512).map(|i| 0x3f80 + (i % 97) as u16).collect();
            let table = s.upload_bf16(&bits, rows, 512).unwrap();
            let table = DramTensor::from_bf16(table, Pad::Zero);
            let ids: Vec<u32> = (0..520).map(|i| (i * (rows / 4) / 520) as u32).collect();
            let each: Vec<u32> = ids.iter().flat_map(|i| i * 4..i * 4 + 4).collect();
            for (block, ids) in [(4, ids), (1, each)] {
                let at = s.upload_bits(&ids, 1, ids.len(), Elem::I32).unwrap();
                let mut call =
                    |s: &mut Session<_>| s.select_row_blocks(&table, &at, block).unwrap();
                let (four, eight) = (traced_us(s, 4, &mut call), traced_us(s, 8, &mut call));
                println!(
                    "MEASURE [host] 2,080 rows of {rows} in blocks of {block}: {:.1} us",
                    (eight - four) / 4.0
                );
                s.free(at).unwrap();
            }
            s.free(table).unwrap();
        }
    });
}
