//! PROBE (`docs/guide/attention.md`): the partials op's programs on each unit's cache, at
//! Inkling's decode (t 1, 3 rows a key/value head) and chunk (t 8, 24 rows) shapes.
#![cfg(not(feature = "silicon"))]

use tt_kernels::attention::{fits_with, BlockItem, Operands, Partials, Softmax};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::Elem;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn programs_placed(
    s: &mut Session<LibTtsim<'_>>,
    f: impl FnOnce(&mut Session<LibTtsim<'_>>),
) -> Vec<std::collections::BTreeMap<u64, u64>> {
    use tt_kernels::program_cache::Event;
    let _ = s.take_program_log();
    s.set_program_log(true);
    f(s);
    let log = s.take_program_log();
    s.set_program_log(false);
    log.into_iter()
        .map(|events| {
            events
                .into_iter()
                .filter_map(|e| match e {
                    Event::Place { hash, words, .. } => {
                        Some((hash, (u64::from(words) * 4).next_multiple_of(16)))
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

#[test]
fn probe_partials_programs() {
    with_session(|s| {
        let (kv, d, l, lb) = (2usize, 128usize, 1024usize, 256usize);
        let nb = l / lb;
        let mut all = std::collections::BTreeMap::new();
        for (t, groups) in [(1usize, 3usize), (8, 3), (32, 3)] {
            let m = t * groups;
            let mask_rows = if t == 1 { 1 } else { t };
            let tiled = t % 32 == 0;
            let softmax = Softmax::BiasPartials {
                row_mask: tt_kernels::attention::partials_row_mask(mask_rows, tiled),
                tiled,
            };
            let per_job = if tiled {
                32
            } else {
                [m, t]
                    .into_iter()
                    .find(|&r| fits_with([r, d, lb, d], 0, Elem::F32, softmax))
                    .unwrap()
            };
            let q = s.upload(&vec![0.5; kv * m * d], kv * m, d).unwrap();
            let k = s.upload(&vec![0.25; kv * l * d], kv * l, d).unwrap();
            let v = s.upload(&vec![0.75; kv * l * d], kv * l, d).unwrap();
            let bias = s.upload(&vec![0.0; kv * m * l], kv * m, l).unwrap();
            let mask = s
                .upload_bits(&vec![0; mask_rows * l], mask_rows, l, Elem::Bool)
                .unwrap();
            let starts: Vec<(usize, usize)> = if per_job >= t {
                (0..groups).step_by(per_job / t).map(|g| (g, 0)).collect()
            } else {
                (0..groups)
                    .flat_map(|g| (0..t).step_by(per_job).map(move |r0| (g, r0)))
                    .collect()
            };
            let mut items = Vec::new();
            for i in 0..kv {
                for &(g, r0) in &starts {
                    for blk in 0..nb {
                        items.push(BlockItem {
                            q: [i * m + g * t + r0, 0],
                            k: [i * l + blk * lb, 0],
                            v: [i * l + blk * lb, 0],
                            c0: blk * lb,
                            o: ((i * groups + g) * nb + blk) * t + r0,
                            row: if mask_rows > 1 { r0 } else { 0 },
                            block: None,
                        });
                    }
                }
            }
            let rows = kv * groups * nb * t;
            let placed = programs_placed(s, |s| {
                let o = s
                    .attention_partials(
                        &Partials {
                            of: Operands {
                                q: &q,
                                k: &k,
                                v: &v,
                                mask: &mask,
                            },
                            bias: &bias,
                            items: &items,
                            index: None,
                            dims: [per_job, d, lb, d],
                            heads: [t, nb * t],
                            rows,
                            scale: 0.088,
                            fidelity: Fidelity::HiFi4,
                        },
                        u64::MAX,
                    )
                    .unwrap();
                s.download(&o).unwrap();
                s.free(o).unwrap();
            });
            let most = placed
                .iter()
                .map(|m| (m.len(), m.values().sum::<u64>()))
                .max_by_key(|x| x.1)
                .unwrap();
            let busiest = placed
                .iter()
                .max_by_key(|m| m.values().sum::<u64>())
                .unwrap();
            let mut sizes: Vec<(u64, u64)> = busiest.iter().map(|(h, b)| (*b, *h)).collect();
            sizes.sort();
            let shared: u64 = busiest
                .iter()
                .filter(|(h, _)| all.contains_key(*h))
                .map(|(_, b)| b)
                .sum();
            println!(
                "MEASURE sizes t {t}: {:?}; bytes shared with earlier shapes {shared}",
                sizes.iter().map(|x| x.0).collect::<Vec<_>>()
            );
            for m in &placed {
                all.extend(m.iter().map(|(a, b)| (*a, *b)));
            }
            println!("MEASURE partials t {t} m {m} per_job {per_job} tiled {tiled}: busiest unit {most:?} (programs, bytes)");
            for x in [q, k, v, bias, mask] {
                s.free(x).unwrap();
            }
        }
        println!(
            "MEASURE partials distinct over all shapes: {} programs, {} bytes",
            all.len(),
            all.values().sum::<u64>()
        );
    });
}
