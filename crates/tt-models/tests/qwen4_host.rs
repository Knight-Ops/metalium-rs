//! Qwen4-35B-A3B on the host (`tt_models::qwen4`), against the pinned checkpoint and the values
//! `crates/tt-models/reference/qwen4_reference.py` prints from `transformers`.
//!
//! These need the weights: `cargo xtask fetch-weights --model qwen4-35b-a3b` (60.2 GB), then
//! `cargo test -p tt-models --features tt-models/weights --test qwen4_host`.

use burn::tensor::{DType, Int, Tensor};
use burn_flex::{Flex, FlexDevice};
use tt_models::generate::EagerDecoder;
use tt_models::llama::Precision;
use tt_models::load::weights_files;
use tt_models::qwen4::model::Qwen4;
use tt_models::qwen4::ple::{NgramHash, NgramTable, TablePlacement};
use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};

/// The n-gram table's page cache, shared by every test here: each reads it under `read()`, and the
/// cold probe, which evicts its pages and counts what stays resident, holds `write()` so no other
/// test's lookups refill them meanwhile (it failed so, "the probe evicted nothing", beside the
/// whole-model tests on parallel threads).
static PAGES: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn pages() -> std::sync::RwLockReadGuard<'static, ()> {
    PAGES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The n-gram table's 128 parts are found in the shards, and they hold exactly the rows the hash
/// addresses. Each row decodes to `dim` BF16 values, and a lookup concatenates them in hash order.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_ngram_table_is_the_one_the_hash_addresses() {
    let _pages = pages();
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let files = weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
    let table = NgramTable::open(&files, &cfg, &hash).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(table.rows(), hash.rows());
    let ids = hash.ids(&mut hash.context(), &[760, 6511, 314]);
    let rows = table.lookup(&ids);
    assert_eq!(rows.len(), 3 * cfg.ple_dim);
    // The last row of the table is padding past every head's range; it is still readable.
    assert_eq!(
        table.row(table.rows() - 1).len(),
        cfg.ple_dim / hash.heads()
    );
    // A row is not all zeros: the rows are trained values, and the scale is finite and non-zero.
    assert!(rows[..128].iter().any(|&b| b & 0x7fff != 0));
    let scale = f32::from_bits(u32::from(table.scale()) << 16);
    assert!(scale.is_finite() && scale != 0.0, "{scale}");
}

/// A lookup large enough to be split over threads (`NgramTable::SPLIT_ROWS`, a 1,024-token chunk's
/// rows and an uneven share) returns what the rows looked up one at a time do, in order, bit for bit;
/// and one just under the split, the same.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn a_split_lookup_is_the_rows_one_at_a_time() {
    let _pages = pages();
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let files = weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
    let table = NgramTable::open(&files, &cfg, &hash).unwrap_or_else(|e| panic!("{e}"));
    let tokens: Vec<u32> = (0..1025u32).map(|i| (1000 + 7919 * i) % 150_000).collect();
    let all = hash.ids(&mut hash.context(), &tokens);
    // A token's rows come 16 at a time; three fewer make the threads' shares uneven.
    let ids = &all[..all.len() - 3];
    assert!(ids.len() >= NgramTable::SPLIT_ROWS && ids.len() % NgramTable::THREADS != 0);
    for ids in [ids, &ids[..NgramTable::SPLIT_ROWS - 1]] {
        let one: Vec<u16> = ids.iter().flat_map(|&id| table.lookup(&[id])).collect();
        assert_eq!(table.lookup(ids), one, "{} rows", ids.len());
    }
}

/// The table read into host memory (`TT_NGRAM_TABLE=ram`) answers every lookup with the bytes the
/// mapped files hold: across every part, the first and last rows of each, and a step's hashed rows.
/// Needs ~29 GB of available memory (the table's 20.5 GB plus the headroom it keeps); refused,
/// it reports why, and the test says so instead of failing.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_table_in_ram_is_the_mapped_table() {
    let _pages = pages();
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let files = weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
    let mapped = NgramTable::open_in(&files, &cfg, &hash, TablePlacement::Storage)
        .unwrap_or_else(|e| panic!("{e}"));
    let t = std::time::Instant::now();
    let ram = match NgramTable::open_in(&files, &cfg, &hash, TablePlacement::Ram) {
        Ok(ram) => ram,
        Err(e) if e.to_string().contains("available") => {
            eprintln!("skipped: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    eprintln!("read into RAM in {:.1} s", t.elapsed().as_secs_f64());
    assert!(ram.in_ram() && !mapped.in_ram());
    assert_eq!(ram.rows(), mapped.rows());
    let part_rows = mapped.rows() / 128;
    for part in 0..128 {
        for id in [part * part_rows, (part + 1) * part_rows - 1] {
            assert_eq!(ram.row(id), mapped.row(id), "row {id}");
        }
    }
    let ids = hash.ids(&mut hash.context(), &[760, 6511, 314, 11, 9906]);
    assert_eq!(ram.lookup(&ids), mapped.lookup(&ids));
}

/// The hash's multipliers, moduli and offsets are the ones the checkpoint stores as buffers
/// (`ple_embedding.{layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets}`, I64), value
/// for value.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_hash_is_the_checkpoints() {
    let _pages = pages();
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let prefix = format!(
        "model.language_model.layers.{}.ple.ple_embedding.",
        cfg.ple_layer
    );
    let mut found = std::collections::HashMap::new();
    for path in weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES) {
        let file = std::fs::File::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
        let bytes = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        for name in [
            "layer_multipliers",
            "ngram_heads_vocab_sizes",
            "ngram_heads_offsets",
        ] {
            if let Ok(t) = tensors.tensor(&format!("{prefix}{name}")) {
                assert_eq!(t.dtype(), safetensors::Dtype::I64, "{name}");
                let v: Vec<u64> = t
                    .data()
                    .chunks(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u64)
                    .collect();
                found.insert(name, v);
            }
        }
        if found.len() == 3 {
            break;
        }
    }
    assert_eq!(found["layer_multipliers"], hash.multipliers());
    assert_eq!(found["ngram_heads_vocab_sizes"], hash.moduli());
    assert_eq!(found["ngram_heads_offsets"], hash.offsets());
}

/// "The capital of France is", in Qwen3.5's BPE vocabulary, which Qwen4 shares.
const FRANCE: [u32; 5] = [760, 6511, 314, 9338, 369];

/// The first token's 16 table rows and its first row's first 8 BF16 values, exactly as
/// `qwen4_reference.py --layers 4 --prompt "The capital of France is"` prints them (`ngram_rows`,
/// `lookup_bf16`): the hash and the FP8 decode bit for bit.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_hash_and_the_lookup_are_the_references_bit_for_bit() {
    let _pages = pages();
    let cfg = QWEN4_35B_A3B;
    let hash = NgramHash::new(&cfg, 0);
    let ids = hash.ids(&mut hash.context(), &FRANCE);
    assert_eq!(
        ids[..16],
        [
            5400450, 11138969, 20352362, 32606316, 47297707, 55376920, 60532479, 79412883,
            80078243, 92417250, 108927314, 110928384, 124576503, 136425375, 142097157, 153104212,
        ]
    );
    let table = NgramTable::open(
        &weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES),
        &cfg,
        &hash,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(table.scale(), 0x3ba8);
    assert_eq!(
        table.lookup(&ids[..1])[..8],
        [0xbe52, 0x3e67, 0xbde7, 0x3e93, 0x3e7c, 0x3f28, 0x3e08, 0xbdd2]
    );
}

/// `qwen4_reference.py --layers 4 --hidden --forced --prompt "The capital of France is"`: the ten
/// most likely tokens after the prompt and their logits, the argmax at every position, and the
/// first four values of each stream at the last position before layers 0 to 3 (`hidden[i]`), then
/// of the head's input (`hidden[4]`, the mixer's read after layer 3).
const FRANCE4_TOP10: [usize; 10] = [
    15529, 108046, 126737, 10600, 41952, 206247, 161090, 9690, 184973, 156819,
];
const FRANCE4_LOGITS: [f32; 10] = [
    1.91854, 1.85939, 1.80172, 1.79927, 1.76714, 1.74682, 1.72473, 1.70578, 1.70222, 1.69835,
];
const FRANCE4_FORCED: [i32; 5] = [19797, 98286, 19983, 9544, 15529];
const FRANCE4_STREAMS: [[[f32; 4]; 4]; 4] = [
    [[-0.001640, 0.001419, -0.000729, -0.001343]; 4],
    [
        [-0.001471, 0.001157, -0.000943, -0.001279],
        [-0.001325, 0.000933, -0.001127, -0.001225],
        [-0.001517, 0.001229, -0.000884, -0.001297],
        [0.008273, -0.053119, -0.036702, 0.033240],
    ],
    [
        [-0.005724, 0.008660, 0.001674, 0.012404],
        [0.018388, 0.000786, -0.000707, -0.003385],
        [-0.005840, 0.000633, -0.000833, -0.000559],
        [0.007006, -0.073052, -0.039468, 0.048547],
    ],
    [
        [-0.002176, 0.000020, 0.000212, -0.001512],
        [0.018170, 0.000617, -0.000695, -0.003620],
        [-0.006966, -0.000580, -0.000810, -0.002300],
        [-0.001173, -0.081510, -0.039263, 0.036443],
    ],
];
const FRANCE4_MIXED: [f32; 4] = [0.384042, -0.840863, -0.083521, -0.062805];

fn top10(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order.truncate(10);
    order
}

fn values<const D: usize>(t: Tensor<Flex, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().to_vec::<f32>().unwrap()
}

/// Printed values are rounded to six decimals: they agree to that, and to a relative 1e-3 beyond.
fn close(got: f32, want: f32) -> bool {
    (got - want).abs() <= 1e-6 + 1e-3 * want.abs()
}

/// The first four layers (DeltaNets 0 to 2, the n-gram layer at 1, attention at 3) load
/// completely and reproduce the reference: every stream before every layer, the head's input, the
/// logits after the prompt, and the argmax at every position.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn four_layers_load_completely_and_reproduce_the_reference_implementation() {
    let _pages = pages();
    let dev = FlexDevice;
    let (model, loaded) =
        Qwen4::<Flex>::qwen4_35b_a3b(4, Precision::F32, &dev).unwrap_or_else(|e| panic!("{e}"));
    // Three DeltaNets of 9 tensors and an attention layer of 6 with its indexer's 3; in each layer two reads of 4
    // tensors and the MoE's router, shared expert (3) and its gate; the n-gram layer's 6; the
    // embedding table, the mixer's read (3) and the head.
    assert_eq!(
        loaded.applied,
        3 * 9 + (6 + 3) + 4 * (8 + 5) + 6 + 5,
        "{loaded:?}"
    );
    let left = |n: &str| {
        n.starts_with("model.visual.")
            || n.starts_with("mtp.")
            || n.contains(".mlp.experts.")
            || n.contains(".ple.ple_embedding.")
            || n.strip_prefix("model.language_model.layers.")
                .and_then(|r| r.split('.').next()?.parse::<usize>().ok())
                .is_some_and(|i| i >= 4)
    };
    assert!(
        loaded.ignored.iter().all(|n| left(n)),
        "{:?}",
        loaded.ignored
    );

    let ids: Vec<u32> = FRANCE.to_vec();
    let mut state = model.state(64, DType::F32, &dev);
    let h = QWEN4_35B_A3B.mixer.hidden;
    let mut worst = 0f32;
    let streams = model.streams_each(&ids, &mut state, &mut |i, x| {
        let x = values(x.clone());
        let last = &x[(ids.len() - 1) * 4 * h..];
        for (s, want) in FRANCE4_STREAMS[i].iter().enumerate() {
            let got = &last[s * h..][..4];
            for (&g, &w) in got.iter().zip(want) {
                worst = worst.max((g - w).abs());
                assert!(
                    close(g, w),
                    "stream {s} before layer {i}: {got:?} vs {want:?}"
                );
            }
        }
    });
    let mixed = values(model.mixed(streams));
    let got = &mixed[(ids.len() - 1) * h..][..4];
    for (&g, &w) in got.iter().zip(&FRANCE4_MIXED) {
        assert!(
            close(g, w),
            "the head's input: {got:?} vs {FRANCE4_MIXED:?}"
        );
    }
    eprintln!("largest stream difference from the reference: {worst:e}");

    let mut state = model.state(64, DType::F32, &dev);
    let logits = values(model.forward_all(&ids, &mut state));
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    let last = &logits[(ids.len() - 1) * vocab..];
    assert_eq!(
        top10(last),
        FRANCE4_TOP10,
        "the ten most likely next tokens"
    );
    let worst = FRANCE4_TOP10
        .iter()
        .zip(FRANCE4_LOGITS)
        .map(|(&i, want)| (last[i] - want).abs())
        .fold(0f32, f32::max);
    eprintln!("largest logit difference from the reference: {worst:e}");
    assert!(worst < 1e-3, "{worst}");
    let forced: Vec<i32> = logits
        .chunks(vocab)
        .map(|row| top10(row)[0] as i32)
        .collect();
    assert_eq!(forced, FRANCE4_FORCED, "the argmax at every position");

    // The eager decoder carries the state token by token: the same argmax at every position.
    let prompt: Vec<i32> = FRANCE.iter().map(|&t| t as i32).collect();
    let one = model.forced(&prompt[..1], &prompt[1..], Precision::F32, &dev);
    let stepped: Vec<i32> = one.logits.iter().map(|row| top10(row)[0] as i32).collect();
    assert_eq!(
        stepped, FRANCE4_FORCED,
        "the argmax at every position, a token at a time"
    );
}

/// `qwen4_reference.py --layers 40 --forced --generate 12 --prompt "The capital of France is"`:
/// the whole model's ten most likely tokens after the prompt, their logits, the argmax at every
/// position, and the greedy continuation (" Paris. The capital of Germany is Berlin. The capital
/// of").
const FRANCE_TOP10: [usize; 10] = [11751, 3750, 31586, 1259, 7201, 264, 7172, 29739, 279, 12812];
const FRANCE_LOGITS: [f32; 10] = [
    17.27728, 15.83889, 15.78984, 15.54919, 14.95683, 14.88476, 14.67858, 14.57044, 14.55943,
    14.45234,
];
const FRANCE_FORCED: [i32; 5] = [2614, 314, 279, 369, 11751];
const FRANCE_ANSWER: [i32; 12] = [
    11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511, 314,
];

/// The full-depth host oracle: all forty layers, the experts and the n-gram table read lazily
/// from the mapped checkpoint, the dense part in F32. Run it alone: 20 GB at its peak, 94 s
/// (the host has 62 GB). It reproduces the reference's next-token distribution after the prompt, the argmax at
/// every position, and greedy decoding through the carried state.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_whole_model_reproduces_the_reference_implementation() {
    let _pages = pages();
    let dev = FlexDevice;
    let (model, loaded) =
        Qwen4::<Flex>::qwen4_35b_a3b(QWEN4_35B_A3B.mixer.layers, Precision::F32, &dev)
            .unwrap_or_else(|e| panic!("{e}"));
    // 30 DeltaNets of 9 tensors and 10 attention layers of 6 with their indexers' 3; in each layer two reads of 4
    // tensors and the MoE's 5; the n-gram layer's 6; the embedding, the mixer's read and the head.
    assert_eq!(
        loaded.applied,
        30 * 9 + 10 * (6 + 3) + 40 * (8 + 5) + 6 + 5,
        "{loaded:?}"
    );

    let ids: Vec<u32> = FRANCE.to_vec();
    let mut state = model.state(64, DType::F32, &dev);
    let logits = values(model.forward_all(&ids, &mut state));
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    let last = &logits[(ids.len() - 1) * vocab..];
    assert_eq!(top10(last), FRANCE_TOP10, "the ten most likely next tokens");
    let worst = FRANCE_TOP10
        .iter()
        .zip(FRANCE_LOGITS)
        .map(|(&i, want)| (last[i] - want).abs())
        .fold(0f32, f32::max);
    eprintln!("largest logit difference from the reference: {worst:e}");
    // Measured: 1.5e-5. The guard is looser because summation order differs between CPUs and
    // libraries, and between the reference's chunked DeltaNet and this model's.
    assert!(worst < 1e-3, "{worst}");
    let forced: Vec<i32> = logits
        .chunks(vocab)
        .map(|row| top10(row)[0] as i32)
        .collect();
    assert_eq!(forced, FRANCE_FORCED, "the argmax at every position");

    let prompt: Vec<i32> = FRANCE.iter().map(|&t| t as i32).collect();
    let answer = model.generate(&prompt, FRANCE_ANSWER.len(), Precision::F32, &dev);
    assert_eq!(answer.tokens, FRANCE_ANSWER, "the greedy continuation");

    // The performance contract's prompt set (`tt_models::prompt_sets::qwen4_35b_a3b`, which
    // `silicon_tp_qwen4` holds the card to): teacher-forced, HuggingFace's top-1 at every
    // position and its five largest logits within the guard above. The set's closest top-1
    // margin is 0.023, so no position is a tie at this model's error.
    let mut worst = 0f32;
    for case in &tt_models::prompt_sets::qwen4_35b_a3b::CASES {
        let n = case.continuation.len();
        let mut ids: Vec<u32> = case.prompt.iter().map(|&t| t as u32).collect();
        ids.extend(case.continuation[..n - 1].iter().map(|&t| t as u32));
        let mut state = model.state(64, DType::F32, &dev);
        let logits = values(model.forward_all(&ids, &mut state));
        let rows = logits.chunks(vocab).skip(case.prompt.len() - 1);
        for (i, ((row, top5), want)) in rows.zip(case.top5).zip(case.logits).enumerate() {
            assert_eq!(
                top10(row)[0] as i32,
                top5[0],
                "{:?}: the top-1 at continuation position {i}",
                case.chat
            );
            for (&id, &v) in top5.iter().zip(want) {
                worst = worst.max((row[id as usize] - v).abs());
            }
        }
    }
    eprintln!("the prompt set: largest top-5 logit difference from the reference {worst:e}");
    assert!(worst < 1e-3, "{worst}");
}

/// The cold-lookup probe (`TT_PROBE_NGRAM_COLD`) drops the table's rows from the page cache, and
/// a lookup then reads the same bytes back from the SSD. It times what the host does before a
/// replay can take its rows (ADR 0007): a decode step's 16 rows and a 16-token chunk's 256, cold
/// and warm, with the hash made once (it was made again every step before 2026-12-15). Other
/// processes mapping the shards keep their pages, so eviction is asserted only to reduce them.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_cold_probe_evicts_the_rows_and_times_the_lookups() {
    let _pages = PAGES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    use std::time::Instant;
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    use tt_models::qwen4::ple::NgramRows;
    let cfg = QWEN4_35B_A3B;
    let t0 = Instant::now();
    let hash = NgramHash::new(&cfg, 0);
    let made = t0.elapsed();
    let files = weights_files(QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
    let table = NgramTable::open(&files, &cfg, &hash).unwrap_or_else(|e| panic!("{e}"));
    let tokens: Vec<u32> = CASES
        .iter()
        .flat_map(|c| c.prompt.iter().chain(c.continuation))
        .map(|&t| t as u32)
        .take(64)
        .collect();
    let us = |t: Instant| t.elapsed().as_secs_f64() * 1e6;
    // A decode step: one token's 16 rows, the context its predecessors leave.
    let steps = |label: &str| {
        let mut context = hash.context();
        let mut times: Vec<f64> = tokens
            .iter()
            .map(|&token| {
                let t = Instant::now();
                let ids = hash.ids(&mut context, &[token]);
                std::hint::black_box(table.lookup(&ids));
                us(t)
            })
            .collect();
        times.sort_by(f64::total_cmp);
        eprintln!(
            "{label}: a step's lookup median {:.1} us, p90 {:.1} us, max {:.1} us",
            times[times.len() / 2],
            times[times.len() * 9 / 10],
            times[times.len() - 1]
        );
    };
    let chunk = |label: &str| {
        let t = Instant::now();
        let ids = hash.ids(&mut hash.context(), &tokens[..16]);
        std::hint::black_box(table.lookup(&ids));
        eprintln!("{label}: a 16-token chunk's lookup {:.1} us", us(t));
    };
    // What a 256-token chunk's replay waits for where its rows are made just before it.
    let long: Vec<u32> = tokens.iter().copied().cycle().take(8192).collect();
    let chunks = |label: &str| {
        let mut times: Vec<[f64; 3]> = long
            .chunks(256)
            .map(|c| {
                let t = Instant::now();
                let ids = hash.ids(&mut hash.context(), c);
                let hashed = us(t);
                let rows = table.lookup(&ids);
                let looked = us(t);
                let wide = rows.iter().map(|&b| f32::from_bits(u32::from(b) << 16));
                std::hint::black_box(wide.collect::<Vec<f32>>());
                [hashed, looked, us(t)]
            })
            .collect();
        times.sort_by(|a, b| a[2].total_cmp(&b[2]));
        let [hashed, looked, all] = times[times.len() / 2];
        eprintln!(
            "{label}: a 256-token chunk's rows median {all:.0} us (hashed at {hashed:.0}, looked up \
             at {looked:.0}), least {:.0} us, {} chunks {:.1} ms",
            times[0][2],
            times.len(),
            times.iter().map(|t| t[2]).sum::<f64>() / 1e3
        );
    };
    let [before, after, all] = NgramRows::probe_evict(&table).unwrap().unwrap();
    eprintln!("evicted: {before} -> {after} resident of {all} pages");
    steps("cold");
    steps("warm");
    NgramRows::probe_evict(&table).unwrap();
    chunk("cold");
    chunk("warm");
    chunks("warm");
    eprintln!(
        "the hash made: {:.1} us (once, at load)",
        made.as_secs_f64() * 1e6
    );
    let [warm, evicted, _] = NgramRows::probe_evict(&table).unwrap().unwrap();
    assert!(warm > 0, "the lookups left no page resident");
    assert!(
        evicted < warm,
        "{warm} -> {evicted}: the probe evicted nothing"
    );
}

/// `qwen4_reference.py --layers 4 --indexer-budget 16 --synthetic 64 --synthetic 300`: the ten most
/// likely tokens and their logits after the synthetic prompts of 64 and 300 tokens, with a QSA
/// budget of four groups (each query past 19 tokens attends to its four best complete groups and
/// its tail; `transformers`' deterministic group choice, the module's tie rule).
const QSA16_TOP10: [[usize; 10]; 2] = [
    [
        5732, 24590, 226922, 208877, 192763, 62450, 65040, 128419, 25172, 80619,
    ],
    [
        100774, 161090, 1845, 5394, 2018, 116676, 127831, 8317, 122403, 136552,
    ],
];
const QSA16_LOGITS: [[f32; 10]; 2] = [
    [
        2.41972, 2.40579, 2.40255, 2.39732, 2.36905, 2.36555, 2.34049, 2.32497, 2.29878, 2.29305,
    ],
    [
        1.71323, 1.65049, 1.58784, 1.56345, 1.54213, 1.53485, 1.50661, 1.50180, 1.50144, 1.50049,
    ],
];

/// The reference script's synthetic prompt of `n` ids.
fn synthetic(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (1000 + 7919 * i) % 150_000).collect()
}

/// QSA past the dense range: the first four layers with the indexer's budget cut to 16 tokens, so
/// the attention layer (3) selects from the 20th token, reproduce the reference's next-token
/// logits after 64 and 300 tokens (a prompt at once, its keys and selections every query's own).
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn four_layers_select_keys_as_the_reference_implementation_does() {
    let _pages = pages();
    let dev = FlexDevice;
    let config = tt_models::qwen4::Qwen4Config {
        indexer_budget: 16,
        ..QWEN4_35B_A3B.with_layers(4)
    };
    assert_eq!(config.dense_limit(), 19);
    let (model, _) = Qwen4::<Flex>::pretrained(
        &config,
        QWEN4_35B_A3B_MODEL,
        &QWEN4_35B_A3B_FILES,
        Precision::F32,
        &dev,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let vocab = QWEN4_35B_A3B.mixer.vocab;
    for (k, n) in [64usize, 300].into_iter().enumerate() {
        let ids = synthetic(n);
        let mut state = model.state(n, DType::F32, &dev);
        let logits = values(model.forward(&ids, &mut state));
        assert_eq!(logits.len(), vocab);
        assert_eq!(
            top10(&logits),
            QSA16_TOP10[k],
            "{n} tokens: the ten most likely"
        );
        let worst = QSA16_TOP10[k]
            .iter()
            .zip(QSA16_LOGITS[k])
            .map(|(&i, want)| (logits[i] - want).abs())
            .fold(0f32, f32::max);
        eprintln!("{n} tokens: largest logit difference from the reference {worst:e}");
        assert!(worst < 1e-3, "{n} tokens: {worst}");
    }
}

/// `qwen4_reference.py --layers 4 --synthetic 2100`, the checkpoint's own budget (2,048 tokens):
/// the last query attends to 512 of its 525 complete groups. `QSA_2100_DENSE` is the same with
/// `--indexer-budget 4096` (every key): the selection moves these logits by up to 8.2e-4.
const QSA_2100_TOP10: [usize; 10] = [
    117053, 113033, 96041, 205393, 5090, 110092, 194434, 5597, 98187, 50666,
];
const QSA_2100_LOGITS: [f32; 10] = [
    2.45065, 2.33140, 2.30960, 2.29443, 2.16617, 2.15960, 2.12265, 2.10735, 2.10120, 2.09548,
];
const QSA_2100_DENSE: [f32; 10] = [
    2.45064, 2.33180, 2.31042, 2.29418, 2.16680, 2.16033, 2.12330, 2.10713, 2.10125, 2.09541,
];

/// QSA at the checkpoint's budget, 2,100 tokens. Over 2,100 tokens the host's token-by-token
/// DeltaNet and the reference's chunked one drift ~2e-3 apart in these logits, more than the
/// selection moves them, so what is held is the selection's own effect: the logits selected minus
/// dense, on the host against the reference's. A host that selected nothing would miss it by
/// 8.2e-4; this one misses by 2.8e-4 (2026-12-15), and the cause was measured: the last query's
/// 512 groups are the reference's but one swap at the threshold (its 512th and 513th, groups 215
/// and 413, scored 4.18415 and 4.18335 there, 0.02% apart, reordered by the host's scores'
/// median 7.7e-4 relative drift). Held within 4e-4.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn four_layers_select_keys_as_the_reference_does_at_the_checkpoints_budget() {
    let _pages = pages();
    let dev = FlexDevice;
    let ids = synthetic(2100);
    let logits = |budget: usize| {
        let config = tt_models::qwen4::Qwen4Config {
            indexer_budget: budget,
            ..QWEN4_35B_A3B.with_layers(4)
        };
        let (model, _) = Qwen4::<Flex>::pretrained(
            &config,
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            Precision::F32,
            &dev,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let mut state = model.state(ids.len(), DType::F32, &dev);
        values(model.forward(&ids, &mut state))
    };
    let selected = logits(QWEN4_35B_A3B.indexer_budget);
    let dense = logits(4096);
    assert_eq!(top10(&selected), QSA_2100_TOP10, "the ten most likely");
    let mut worst = 0f32;
    let mut moved = 0f32;
    for (k, &i) in QSA_2100_TOP10.iter().enumerate() {
        let want = QSA_2100_LOGITS[k] - QSA_2100_DENSE[k];
        let got = selected[i] - dense[i];
        worst = worst.max((got - want).abs());
        moved = moved.max(want.abs());
    }
    eprintln!("the selection's effect: largest {moved:e} (reference), host off by {worst:e}");
    assert!(
        moved > 5e-4,
        "the reference's selection moves the logits: {moved}"
    );
    assert!(worst < 4e-4, "{worst}");
}

/// The multi-token-prediction layer loads completely and reproduces `transformers`' layer behind
/// vLLM's sum (`reference/qwen4_mtp_reference.py`): on streams made of the token table, each row's
/// five largest logits, and those of a second step on its own streams and guess. The control:
/// another row's streams, whose guesses the reference prints too.
#[test]
#[cfg_attr(
    not(feature = "weights"),
    ignore = "needs --features tt-models/weights"
)]
fn the_mtp_layer_guesses_as_the_reference_does() {
    use tt_models::generate::FixedShapeCache;
    use tt_models::pipeline::Enter;
    use tt_models::qwen4::mtp::Mtp;
    const IDS: [i32; 21] = [
        9707, 11, 1246, 525, 498, 3351, 30, 358, 1079, 14589, 369, 279, 9104, 311, 2525, 705, 323,
        1221, 582, 646, 728,
    ];
    let _pages = pages();
    let dev = FlexDevice;
    let cfg = QWEN4_35B_A3B;
    let (mtp, loaded) = Mtp::<Flex>::pretrained(
        &cfg,
        QWEN4_35B_A3B_MODEL,
        &QWEN4_35B_A3B_FILES,
        Precision::F32,
        &dev,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    // Two norms, two projections, the attention's 6 and its indexer's 3, two reads of 4, the router,
    // the shared expert's 3 and its gate, the mixer's read of 3, the token table and the head.
    assert_eq!(loaded.applied, 4 + 9 + 8 + 5 + 3 + 2, "{loaded:?}");
    let left = |n: &String| !n.starts_with("mtp.") || n.contains(".mlp.experts.");
    assert!(loaded.ignored.iter().all(left), "{:?}", loaded.ignored);

    let n = IDS.len() - 1;
    let ids = |t: Vec<i32>| {
        let len = t.len();
        Tensor::<Flex, 1, Int>::from_ints(&t[..], &dev).reshape([1, len])
    };
    let at = |p: usize| Tensor::<Flex, 1, Int>::from_ints([p as i32], &dev);
    let streams = |shift: usize| {
        let of = |s: usize| {
            let row = |t: usize| IDS[((t + n - shift) % n + 5 * s) % n];
            let rows = mtp.embedded(ids((0..n).map(row).collect()));
            rows.mul_scalar((s + 1) as f64)
        };
        Tensor::cat((0..cfg.hc_count).map(of).collect(), 1)
    };
    let top5 = |row: &[f32]| -> Vec<(usize, f32)> {
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        order[..5].iter().map(|&i| (i, row[i])).collect()
    };
    let len = 64;
    let mut worst = 0f32;
    let mut same = |got: &[f32], want: &[(usize, f32); 5], what: &str| {
        let got = top5(got);
        for (&(i, x), &(j, y)) in got.iter().zip(want) {
            assert!(i == j && close(x, y), "{what}: {got:?} vs {want:?}");
            worst = worst.max((x - y).abs());
        }
    };
    let run = |streams: Tensor<Flex, 2>, next: Vec<i32>, from: usize, cache: &mut _| {
        let x = mtp.fused(streams, ids(next));
        let pass = mtp
            .layer()
            .held_pass(Enter::Streams(x), at(from), None, len, cache);
        FixedShapeCache::<Flex>::set_state(cache, pass.state);
        (values(pass.out), pass.streams.expect("the last layer's"))
    };
    let mut cache = mtp.layer().fixed_cache(len, DType::F32, &dev);
    let vocab = cfg.mixer.vocab;
    let (logits, own) = run(streams(0), IDS[1..].to_vec(), 0, &mut cache);
    for (t, want) in MTP_TOP5.iter().enumerate() {
        same(&logits[t * vocab..][..vocab], want, &format!("row {t}"));
    }
    let guess = top5(&logits[(n - 1) * vocab..])[0].0 as i32;
    let (second, _) = run(own.narrow(0, n - 1, 1), vec![guess], n, &mut cache);
    same(&second, &MTP_SECOND, "the second step");

    let mut cache = mtp.layer().fixed_cache(len, DType::F32, &dev);
    let (moved, _) = run(streams(1), IDS[1..].to_vec(), 0, &mut cache);
    same(
        &moved[(n - 1) * vocab..],
        &MTP_CONTROL,
        "another row's streams",
    );
    assert_ne!(MTP_CONTROL[0].0, MTP_TOP5[n - 1][0].0);
    eprintln!("the largest difference: {worst:e}");
}

/// `reference/qwen4_mtp_reference.py`: each row's five largest logits.
const MTP_TOP5: [[(usize, f32); 5]; 20] = [
    [
        (11, 12.5807),
        (999, 11.9449),
        (3966, 10.6453),
        (310, 10.6394),
        (2357, 10.505),
    ],
    [
        (3018, 10.6346),
        (310, 10.2716),
        (364, 9.5141),
        (854, 8.748),
        (222678, 8.678),
    ],
    [
        (8502, 7.0801),
        (94793, 5.9677),
        (43948, 5.9652),
        (88554, 5.9477),
        (32678, 5.8937),
    ],
    [
        (11, 10.2053),
        (2095, 7.9141),
        (33, 7.7715),
        (16, 7.3378),
        (21, 7.3296),
    ],
    [
        (11, 10.9169),
        (813, 10.1691),
        (97913, 10.1099),
        (20, 9.9676),
        (19, 9.8773),
    ],
    [
        (220, 13.0849),
        (11, 12.6724),
        (9616, 11.3686),
        (535, 11.1761),
        (18, 11.1393),
    ],
    [
        (6550, 12.5605),
        (69, 12.5145),
        (7320, 12.157),
        (26619, 11.6739),
        (82216, 11.4733),
    ],
    [
        (2095, 9.8947),
        (32, 9.1858),
        (1743, 8.8476),
        (1643, 8.4661),
        (15121, 8.4415),
    ],
    [
        (415, 5.6434),
        (184973, 5.6258),
        (161090, 5.453),
        (185891, 5.4288),
        (9227, 5.42),
    ],
    [
        (264, 9.7607),
        (279, 9.4899),
        (2128, 9.0165),
        (318, 8.71),
        (3627, 8.5853),
    ],
    [
        (30, 9.6449),
        (32, 8.9643),
        (33, 8.5435),
        (3296, 8.2219),
        (220, 7.9823),
    ],
    [
        (220, 16.7383),
        (264, 13.3939),
        (279, 11.9294),
        (198, 11.8675),
        (449, 11.5759),
    ],
    [
        (11, 13.6763),
        (220, 11.3675),
        (310, 10.7073),
        (357, 10.2672),
        (999, 10.2426),
    ],
    [
        (9, 12.5488),
        (82, 10.9039),
        (64, 9.8604),
        (2818, 9.7363),
        (1082, 9.7325),
    ],
    [
        (64, 9.901),
        (1619, 8.9723),
        (70, 8.8956),
        (69, 8.8877),
        (30, 8.7042),
    ],
    [
        (22, 11.3877),
        (11, 11.257),
        (264, 11.0185),
        (220, 10.9295),
        (43, 10.8449),
    ],
    [
        (79, 10.207),
        (1815, 9.8129),
        (70, 9.506),
        (83, 9.4863),
        (16, 9.3441),
    ],
    [
        (264, 9.7796),
        (303, 9.6181),
        (30, 8.9259),
        (2779, 8.4377),
        (220, 8.4338),
    ],
    [
        (2818, 9.5497),
        (332, 8.2906),
        (102486, 7.7585),
        (11242, 7.7487),
        (3, 7.7229),
    ],
    [
        (11, 13.3025),
        (5205, 12.5214),
        (220, 12.0652),
        (3709, 11.4234),
        (310, 11.0335),
    ],
];
const MTP_SECOND: [(usize, f32); 5] = [
    (3709, 11.4304),
    (220, 10.8056),
    (2018, 10.3692),
    (264, 10.1829),
    (449, 10.1271),
];
const MTP_CONTROL: [(usize, f32); 5] = [
    (32, 7.6584),
    (15, 7.3703),
    (17, 7.2921),
    (19, 7.1533),
    (21, 7.0173),
];
