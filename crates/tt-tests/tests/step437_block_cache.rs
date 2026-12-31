//! A key/value cache laid by block of positions (`tt_kernels::block_cache`, ADR 0009): positions'
//! rows written where they go, and chosen blocks taken as rows.
//!
//! The claims, bit for bit against a host model, for blocks of 4, 8 and 16 positions, one head and
//! two, values lying as a projection's columns and as a head's rows after another, one position,
//! part of a tile row, several, from an aligned start and not, positions along a row and a column:
//! - a write changes the named positions of every head and nothing else;
//! - a take is the named blocks' rows, head by head, repeated ids and the last block included.
//!
//! Negative control: the model of a write one position on is another cache. A position past the
//! cache is refused.

use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem, Pad};
use tt_tests::kept::runs_again;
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

/// Head `h`'s value at position `p`, column `c`: distinct, exact in BF16.
fn value(elem: Elem, h: usize, p: usize, c: usize) -> u32 {
    let i = (h * 7919 + p * 257 + c) as u32;
    match elem {
        Elem::BF16 => (0x3f80 + i % 0x3f00) << 16,
        _ => 0x3f80_0000 + i,
    }
}

fn upload<T: tt_device::Transport>(
    s: &mut Session<T>,
    bits: &[u32],
    cols: usize,
    elem: Elem,
) -> DramTensor {
    let rows = bits.len() / cols;
    if elem == Elem::BF16 {
        let half: Vec<u16> = bits.iter().map(|b| (b >> 16) as u16).collect();
        DramTensor::from_bf16(s.upload_bf16(&half, rows, cols).unwrap(), Pad::Zero)
    } else {
        s.upload_bits(bits, rows, cols, elem).unwrap()
    }
}

fn bits<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    if t.elem == Elem::BF16 {
        s.download_bf16(&t.as_bf16().unwrap())
            .unwrap()
            .iter()
            .map(|&x| u32::from(x) << 16)
            .collect()
    } else {
        s.download_bits(t).unwrap()
    }
}

/// `(row, column)` of head `h`'s position `p`, column `c` in the cache's matrix.
fn place(block: usize, d: usize, h: usize, p: usize, c: usize) -> (usize, usize) {
    let at = p % block * d + c;
    let (face, r, col) = (at / 256, at / 16 % 16, at % 16);
    (
        p / block * 32 + face / 2 * 16 + r,
        h * 32 + face % 2 * 16 + col,
    )
}

fn writes(tiles: TileChoice, elem: Elem) {
    open(tiles, |s| {
        let mut n = 0;
        for (kv, block) in [(2usize, 4usize), (1, 8), (2, 16)] {
            let (d, blocks) = (1024 / block, 24usize);
            for (start, t) in [
                (0usize, 1usize),
                (13, 1),
                (6, 5),
                (32, 32),
                (31, 40),
                (0, 96),
            ] {
                if start + t > blocks * block {
                    continue;
                }
                for stacked in [false, true] {
                    // A head's rows after another's lie on tile rows only for whole ones, or
                    // together inside one.
                    if stacked && t % 32 != 0 && kv * t > 32 {
                        continue;
                    }
                    let old: Vec<u32> = (0..blocks * 32 * kv * 32)
                        .map(|i| value(elem, 5, i, 0))
                        .collect();
                    let cache = upload(s, &old, kv * 32, elem);
                    let new = |h: usize, i: usize, c: usize| value(elem, h, 1000 + i, c);
                    let (rows, cols) = if stacked { (kv * t, d) } else { (t, kv * d) };
                    let v: Vec<u32> = (0..rows * cols)
                        .map(|x| {
                            let (r, c) = (x / cols, x % cols);
                            if stacked {
                                new(r / t, r % t, c)
                            } else {
                                new(c / d, r, c % d)
                            }
                        })
                        .collect();
                    let heads: Vec<[usize; 2]> = (0..kv)
                        .map(|h| if stacked { [h * t, 0] } else { [0, h * d] })
                        .collect();
                    let v = upload(s, &v, cols, elem);
                    let at: Vec<u32> = (start..start + t).map(|p| p as u32).collect();
                    let column = n % 2 == 0;
                    let shape = if column { [t, 1] } else { [1, t] };
                    let at = s.upload_bits(&at, shape[0], shape[1], Elem::I32).unwrap();
                    runs_again(s, "a write", |s| {
                        s.write_blocks(&cache, &at, &v, &heads, d).unwrap();
                    });
                    let got = bits(s, &cache);
                    let model = |from: usize| {
                        let mut want = old.clone();
                        for (h, i) in (0..kv).flat_map(|h| (0..t).map(move |i| (h, i))) {
                            for c in 0..d {
                                let (r, col) = place(block, d, h, from + i, c);
                                if r < blocks * 32 {
                                    want[r * kv * 32 + col] = new(h, i, c);
                                }
                            }
                        }
                        want
                    };
                    let what = format!(
                        "{kv} heads, blocks of {block}, {t} from {start}, stacked {stacked}"
                    );
                    assert!(got == model(start), "{what}");
                    assert!(got != model(start + 1), "{what}: the next position's");
                    for t in [cache, v, at] {
                        s.free(t).unwrap();
                    }
                    n += 1;
                }
            }
        }
        println!("MEASURE {n} writes bit for bit, {elem:?}");
    });
}

fn takes(tiles: TileChoice, elem: Elem, sizes: &[usize]) {
    open(tiles, |s| {
        for (kv, block) in [(2usize, 4usize), (1, 8), (2, 16)] {
            let (d, blocks) = (1024 / block, 40usize);
            let mut m = vec![0u32; blocks * 32 * kv * 32];
            for (h, p) in (0..kv).flat_map(|h| (0..blocks * block).map(move |p| (h, p))) {
                for c in 0..d {
                    let (r, col) = place(block, d, h, p, c);
                    m[r * kv * 32 + col] = value(elem, h, p, c);
                }
            }
            let cache = upload(s, &m, kv * 32, elem);
            for &n in sizes {
                let mut ids: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % blocks).collect();
                (ids[0], ids[1]) = (blocks - 1, 0);
                let at: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
                let at = s.upload_bits(&at, 1, n, Elem::I32).unwrap();
                let y = runs_again(s, "a take", |s| s.take_blocks(&cache, &at, d).unwrap());
                let want: Vec<u32> = (0..kv)
                    .flat_map(|h| ids.iter().map(move |i| (h, i)))
                    .flat_map(|(h, i)| (0..block).map(move |p| (h, i * block + p)))
                    .flat_map(|(h, p)| (0..d).map(move |c| value(elem, h, p, c)))
                    .collect();
                assert!(
                    bits(s, &y) == want,
                    "{kv} heads, {n} blocks of {block}, {elem:?}"
                );
                s.free(at).unwrap();
                s.free(y).unwrap();
            }
            s.free(cache).unwrap();
        }
        println!("MEASURE takes of {sizes:?} blocks bit for bit, {elem:?}");
    });
}

#[test]
fn a_write_changes_its_positions_alone() {
    let tiles = || {
        if cfg!(feature = "silicon") {
            TileChoice::All
        } else {
            TileChoice::Count(2)
        }
    };
    writes(tiles(), Elem::BF16);
    writes(tiles(), Elem::F32);
}

#[test]
fn a_take_is_the_named_blocks_rows() {
    takes(TileChoice::Count(3), Elem::F32, &[8, 40]);
    #[cfg(feature = "silicon")]
    takes(TileChoice::All, Elem::BF16, &[8, 40, 520]);
}

/// A position past the cache stops the mover before it writes.
#[test]
fn a_position_past_the_cache_is_refused() {
    open(TileChoice::Count(1), |s| {
        let cache = upload(s, &vec![0; 8 * 32 * 32], 32, Elem::F32);
        let v = upload(s, &vec![0; 256], 256, Elem::F32);
        let at = s.upload_bits(&[32], 1, 1, Elem::I32).unwrap();
        let done = s
            .write_blocks(&cache, &at, &v, &[[0, 0]], 256)
            .and_then(|()| s.sync());
        assert!(done.is_err(), "position 32 of 32");
    });
}

/// A step's and a chunk's write, and a step's take of 520 blocks, at Qwen4's shapes: times.
#[test]
#[cfg_attr(not(feature = "silicon"), ignore = "a card's time")]
fn how_long_they_take() {
    // Sixteen a trace: one short op's replay is mostly the replay's own cost.
    const OPS: usize = 16;
    fn us<T: tt_device::Transport>(
        s: &mut Session<T>,
        f: impl Fn(&mut Session<T>) -> Option<DramTensor>,
    ) -> [f64; 2] {
        s.begin_trace().unwrap();
        let made: Vec<_> = (0..OPS).filter_map(|_| f(s)).collect();
        let id = s.end_trace().unwrap();
        let mut us: Vec<f64> = (0..24)
            .map(|_| {
                let start = std::time::Instant::now();
                s.replay(id).unwrap();
                s.sync().unwrap();
                start.elapsed().as_secs_f64() * 1e6 / OPS as f64
            })
            .collect();
        us.sort_by(f64::total_cmp);
        s.release_trace(id).unwrap();
        for y in made {
            s.free(y).unwrap();
        }
        [us[0], us[us.len() / 2]]
    }
    open(TileChoice::All, |s| {
        let (kv, d, blocks) = (2usize, 256usize, 32_768usize);
        let cache = upload(s, &vec![0; blocks * 32 * kv * 32], kv * 32, Elem::BF16);
        for t in [1usize, 256, 1024] {
            let v = upload(s, &vec![0; t * kv * d], kv * d, Elem::BF16);
            let at: Vec<u32> = (0..t as u32).map(|i| 777 + i).collect();
            let at = s.upload_bits(&at, 1, t, Elem::I32).unwrap();
            let took = us(s, |s| {
                s.write_blocks(&cache, &at, &v, &[[0, 0], [0, d]], d)
                    .unwrap();
                None
            });
            println!("MEASURE [host] {t} positions written: {took:.1?} us (fastest, median)");
            s.free(at).unwrap();
            s.free(v).unwrap();
        }
        for n in [520usize, 2048] {
            let at: Vec<u32> = (0..n).map(|i| (i * 61 % blocks) as u32).collect();
            let at = s.upload_bits(&at, 1, n, Elem::I32).unwrap();
            let took = us(s, |s| Some(s.take_blocks(&cache, &at, d).unwrap()));
            println!(
                "MEASURE [host] {n} blocks of {kv} heads taken: {took:.1?} us (fastest, median)"
            );
            s.free(at).unwrap();
        }
    });
}
