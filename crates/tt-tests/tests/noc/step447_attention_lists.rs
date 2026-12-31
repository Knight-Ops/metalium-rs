//! Step 447: what a bounded attention's trace keeps in GDDR, by kind of entry, on a dummy card
//! (`tt-dummy`): 960 rows of 16 heads over a long cache, as Muse Glimmer's global attention runs them
//! on one card. A model holds such a trace a layer for each chunk length, so its lists are bounded here
//! ([`MOST_MB`]). No card is opened; the lists are the ones a card's replay reads.
#![cfg(not(feature = "silicon"))]

use tt_isa::dm::{self, op, record};
use tt_kernels::attention_bounded::{
    ops_on, shape, shape_of_rows, Bias, Block, Chain, ExpOn, Segment,
};
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::TileChoice;
use tt_kernels::tensor::Elem;

const D: usize = 128;
const HEADS: usize = 16;
const ROWS: usize = 960;

/// `(keys, the most MB of lists, of programs)`.
const MOST_MB: [(usize, f64, f64); 2] = [(66_240, 6.2, 4.4), (263_040, 20.0, 4.4)];

fn name(head: u32) -> String {
    let known = [
        (op::PAIR, "PAIR"),
        (op::PAIR_CALL, "PAIR_CALL"),
        (op::CB, "CB"),
        (op::RELEASED, "RELEASED"),
        (op::READ, "READ"),
        (op::READ_L1, "READ_L1"),
        (op::CREDIT, "CREDIT"),
        (op::WAIT_CREDIT, "WAIT_CREDIT"),
        (op::LOOP, "LOOP (its body not counted apart)"),
        (op::WAIT, "WAIT (padding too)"),
        (op::BARRIER, "BARRIER"),
        (op::LAUNCH, "LAUNCH"),
        (op::KERNEL_WAIT, "KERNEL_WAIT"),
        (op::COPY_WORDS, "COPY_WORDS"),
        (record::GATHER, "GATHER record"),
        (record::READ_RUN, "READ_RUN record"),
        (record::WRITE_RUN, "WRITE_RUN record"),
    ];
    let found = known.iter().find(|k| k.0 == head);
    found.map_or_else(|| format!("{head:#x}"), |k| k.1.into())
}

/// Run a gate in a child process: it reads [`ops_on`], a count of the whole process, and other gates fork while it works.
fn in_child(gate: impl FnOnce()) {
    if let Err(e) = tt_ttsim::fork_scope(gate) {
        panic!("{e}");
    }
}

#[test]
fn a_long_attention_s_lists_stay_short() {
    in_child(|| {
        let fixture = tt_dummy::Fixture::from_env().unwrap_or_else(|e| panic!("{e}"));
        for (keys, most_lists, most_programs) in MOST_MB {
            let images = tt_firmware_images::ROLES;
            let mut s = tt_dummy::open_session(&fixture, 0, images, TileChoice::All).unwrap();
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .unwrap();
            s.set_batching(true).unwrap();
            let q = s
                .upload(&vec![0.0; HEADS * ROWS * D], HEADS * ROWS, D)
                .unwrap();
            let mut put = |rows: usize, cols: usize| {
                s.upload_bf16_weight(&vec![0; rows * cols], rows, cols)
                    .unwrap()
            };
            let [ck, cv, ok, ov] = [keys, keys, ROWS, ROWS].map(|n| put(n, D));
            let (cb, ob) = (put(keys, 1), put(ROWS, ROWS));
            let segments = [
                Segment {
                    k: &ck,
                    v: &cv,
                    bias: Some((&cb, Bias::One)),
                },
                Segment {
                    k: &ok,
                    v: &ov,
                    bias: Some((&ob, Bias::Each)),
                },
            ];
            let (g, lb) = shape([D, D], HEADS, ROWS / 32, &[keys, ROWS], Elem::BF16, 120).unwrap();
            let blocks = |segment: usize, keys: usize, col: usize| {
                (0..keys).step_by(lb).map(move |at| Block {
                    segment,
                    keys: lb.min(keys - at),
                    k: [at, 0],
                    v: [at, 0],
                    bias: [at, col],
                })
            };
            let chains: Vec<Chain> = (0..ROWS)
                .step_by(32)
                .flat_map(|tr| (0..HEADS).step_by(g).map(move |first| (tr, first)))
                .map(|(tr, first)| Chain {
                    q: (first..first + g).map(|h| [h * ROWS + tr, 0]).collect(),
                    o: (first..first + g).map(|h| [tr, h * D]).collect(),
                    blocks: blocks(0, keys, 0).chain(blocks(1, ROWS, tr)).collect(),
                    partial: None,
                })
                .collect();
            s.begin_trace().unwrap();
            let out = s
                .attention_bounded(
                    &q,
                    &segments,
                    &chains,
                    &tt_kernels::attention::OnlineHeads {
                        dims: [D, lb, D],
                        scale: 1.0,
                        fidelity: Fidelity::HiFi2,
                    },
                    [ROWS, HEADS * D],
                    u64::MAX,
                )
                .unwrap();
            let id = s.end_trace().unwrap();
            let units = s.trace_footprint(id).unwrap();
            let units: Vec<_> = units.iter().flatten().collect();
            let mb = |bytes: u64| bytes as f64 / 1e6;
            let lists = mb(units.iter().map(|u| u.gddr_bytes).sum());
            let programs = mb(units.iter().map(|u| u.program_store_bytes).sum());
            let mut heads = std::collections::BTreeMap::new();
            for (&head, &n) in units.iter().flat_map(|u| &u.stream.heads) {
                *heads.entry(head).or_insert(0u64) += u64::from(n);
            }
            let entries: u64 = units.iter().map(|u| u64::from(u.stream.entries)).sum();
            println!(
            "{keys} keys, {g} heads by {lb}: {lists:.2} MB of lists, {programs:.2} MB of programs, \
             {entries} entries ({:.2} MB)",
            mb(entries * dm::ENTRY_BYTES)
        );
            for (head, n) in heads {
                let span = record::len(head).max(1) as u64;
                println!(
                    "  {:<34} {n:>9}  {:>7.2} MB",
                    name(head),
                    mb(n * span * dm::ENTRY_BYTES)
                );
            }
            assert!(
                lists <= most_lists && programs <= most_programs,
                "{lists} MB of lists, {programs} of programs"
            );
            drop(out);
        }
    });
}

/// On all of a card's units a chunk of 960 rows of 16 heads has the pack role exponentiate, but neither a
/// drafted round of five tile rows a slot nor a step of one does, however many pieces their keys are cut in.
#[test]
fn only_a_chunk_exponentiates_as_it_packs() {
    in_child(|| {
        const KEYS: usize = 17_280;
        let fixture = tt_dummy::Fixture::from_env().unwrap_or_else(|e| panic!("{e}"));
        let images = tt_firmware_images::ROLES;
        let mut s = tt_dummy::open_session(&fixture, 0, images, TileChoice::All).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // `(slots or heads, tile rows of each, whether they are heads over the same keys)`.
        for (stacks, rows, heads, by) in [
            (HEADS, ROWS / 32, true, ExpOn::Pack),
            (3, 5, false, ExpOn::Math),
            (4, 5, false, ExpOn::Math),
            (3, 1, false, ExpOn::Math),
        ] {
            let caches = if heads { 1 } else { stacks };
            let len = stacks * rows * 32;
            let q = s.upload(&vec![0.0; len * D], len, D).unwrap();
            let [k, v] = [(); 2].map(|()| {
                s.upload_bf16_weight(&vec![0; caches * KEYS * D], caches * KEYS, D)
                    .unwrap()
            });
            let segments = [Segment {
                k: &k,
                v: &v,
                bias: None,
            }];
            let (g, lb) = match heads {
                true => shape([D, D], stacks, rows, &[KEYS], Elem::BF16, 120).unwrap(),
                false => {
                    let of = shape_of_rows([D, D], [1, rows], stacks, &[KEYS], Elem::BF16, 120);
                    let (_, g, lb) = of.unwrap();
                    (g, lb)
                }
            };
            // `(stack, tile row)` of each item: a chain takes `g` heads of one row, or `g` rows of one slot.
            let items: Vec<(usize, usize)> = match heads {
                true => (0..rows)
                    .flat_map(|r| (0..stacks).map(move |h| (h, r)))
                    .collect(),
                false => (0..stacks)
                    .flat_map(|n| (0..rows).map(move |r| (n, r)))
                    .collect(),
            };
            let chains: Vec<Chain> = items
                .chunks(g)
                .map(|items| {
                    let at: Vec<_> = items
                        .iter()
                        .map(|(n, r)| [(n * rows + r) * 32, 0])
                        .collect();
                    let from = if heads { 0 } else { items[0].0 * KEYS };
                    let blocks = (0..KEYS).step_by(lb).map(|key| Block {
                        segment: 0,
                        keys: lb.min(KEYS - key),
                        k: [from + key, 0],
                        v: [from + key, 0],
                        bias: [0, 0],
                    });
                    Chain {
                        q: at.clone(),
                        o: at,
                        blocks: blocks.collect(),
                        partial: None,
                    }
                })
                .collect();
            let before = [ExpOn::Math, ExpOn::Pack].map(ops_on);
            let out = s
                .attention_bounded(
                    &q,
                    &segments,
                    &chains,
                    &tt_kernels::attention::OnlineHeads {
                        dims: [D, lb, D],
                        scale: 1.0,
                        fidelity: Fidelity::HiFi2,
                    },
                    [len, D],
                    u64::MAX,
                )
                .unwrap();
            let ran = [ExpOn::Math, ExpOn::Pack].map(|on| ops_on(on) - before[on as usize]);
            let want = [ExpOn::Math, ExpOn::Pack].map(|on| u64::from(on == by));
            assert_eq!(
                ran,
                want,
                "{stacks} by {rows} tile rows, {} chains",
                chains.len()
            );
            for t in [out, q, k, v] {
                s.free(t).unwrap();
            }
        }
    });
}
