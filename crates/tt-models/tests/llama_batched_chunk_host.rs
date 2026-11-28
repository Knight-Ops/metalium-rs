//! Several prompts in one prefill chunk (`docs/plans/batched-decode.md`, W3), on burn-flex: a
//! Llama's chunk over a batched cache (`[n, c]` tokens, every sequence from one start) is each
//! sequence's batch-1 chunk, row for row. Its logits are each sequence's alone, and its keys and
//! values land in each sequence's own block, bit for bit, in both cache layouts, through a first
//! chunk and a chunk that attends to the first's prefix. The silicon gate is
//! `step277_batched_decode`; this catches the model's indexing before any card time.

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_models::kv_cache::CacheLayout;
use tt_models::llama::{Llama, LlamaCache, LlamaConfig};

const MAX_LEN: usize = 16;
const SEQUENCES: usize = 3;

fn config(kv_heads: usize, tied_head: bool) -> LlamaConfig {
    LlamaConfig {
        hidden: 64,
        heads: 4,
        kv_heads,
        head_dim: 16,
        ff: 96,
        vocab: 50,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head,
    }
}

fn prompt(seq: usize, len: usize, vocab: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((3 + 11 * i * i + 7 * i + 13 * seq + 5 * seq * i) % vocab) as i32)
        .collect()
}

fn ids(rows: &[Vec<i32>]) -> Tensor<Flex, 2, Int> {
    let c = rows[0].len();
    let flat: Vec<i32> = rows.iter().flatten().copied().collect();
    Tensor::from_data(TensorData::new(flat, [rows.len(), c]), &FlexDevice)
}

fn index(i: usize) -> Tensor<Flex, 1, Int> {
    Tensor::from_data(TensorData::new(vec![i as i32], [1]), &FlexDevice)
}

fn bits(t: Tensor<Flex, 2>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// `(start, n, c, len)`: a chunk of `c` rows, `n` of them the prompt's, attending to `len`.
const CHUNKS: [(usize, usize, usize, usize); 2] = [(0, 8, 8, 8), (8, 3, 4, 16)];

/// Each chunk of `prompts` through `cache`, returning each chunk's logits.
fn run(
    model: &Llama<Flex>,
    cache: &mut LlamaCache<Flex>,
    prompts: &[Vec<i32>],
) -> Vec<Tensor<Flex, 2>> {
    use tt_models::generate::FixedShapeDecoder;
    CHUNKS
        .iter()
        .map(|&(start, n, c, len)| {
            let rows: Vec<Vec<i32>> = prompts
                .iter()
                .map(|p| {
                    let mut r = p[start..start + n].to_vec();
                    r.resize(c, 0);
                    r
                })
                .collect();
            let (logits, state) = model.chunk(ids(&rows), index(start), index(n - 1), len, cache);
            cache.set_state(state);
            logits
        })
        .collect()
}

// Both tests compare f32 bits. Enabling the FP16 target feature changes LLVM's
// FP codegen by a few ULP, so this bit-exact CPU oracle only holds in a build
// without it. The ordinary x86-64 CI lane has no such feature enabled.
#[cfg_attr(
    target_feature = "fp16",
    ignore = "bit-exact F32 oracle needs FP16 codegen disabled"
)]
#[test]
fn a_batched_chunk_is_each_sequences_chunk_alone() {
    for (what, cfg) in [
        ("multi-head, tied", config(4, true)),
        ("grouped-query 2:1, untied", config(2, false)),
    ] {
        let model = Llama::<Flex>::new(&cfg, &FlexDevice);
        let prompts: Vec<Vec<i32>> = (0..SEQUENCES).map(|s| prompt(s, 11, cfg.vocab)).collect();
        let layouts = [
            CacheLayout::for_heads(cfg.kv_heads, cfg.head_dim),
            CacheLayout::HeadMajor {
                kv_heads: cfg.kv_heads,
                head_dim: cfg.head_dim,
            },
        ];
        for layout in layouts {
            let cache = |n| {
                model.fixed_batched_cache_in_as(
                    MAX_LEN,
                    n,
                    layout,
                    DType::F32,
                    DType::F32,
                    &FlexDevice,
                )
            };
            let mut batched = cache(SEQUENCES);
            let together = run(&model, &mut batched, &prompts);
            for (seq, p) in prompts.iter().enumerate() {
                let mut single = cache(1);
                let alone = run(&model, &mut single, std::slice::from_ref(p));
                for (chunk, (t, a)) in together.iter().zip(&alone).enumerate() {
                    let row = t.clone().slice([seq..seq + 1, 0..cfg.vocab]);
                    assert_eq!(
                        bits(row),
                        bits(a.clone()),
                        "{what}, {layout:?}: sequence {seq}'s logits after chunk {chunk}"
                    );
                }
                for (i, (t, a)) in batched.state().iter().zip(single.state()).enumerate() {
                    let [_, c1, c2, c3] = t.dims();
                    let block = t.clone().slice([seq..seq + 1, 0..c1, 0..c2, 0..c3]);
                    assert_eq!(
                        block.into_data().to_vec::<f32>().unwrap(),
                        a.into_data().to_vec::<f32>().unwrap(),
                        "{what}, {layout:?}: sequence {seq}'s block of state tensor {i}"
                    );
                }
            }
        }
    }
}

/// The control: a sequence's prompt given another's row in the batched chunk changes its logits
/// and its block, so the test tells the rows apart.
#[cfg_attr(
    target_feature = "fp16",
    ignore = "bit-exact F32 oracle needs FP16 codegen disabled"
)]
#[test]
fn a_sequence_given_anothers_rows_leaves_its_own_chunk() {
    let cfg = config(2, false);
    let model = Llama::<Flex>::new(&cfg, &FlexDevice);
    let prompts: Vec<Vec<i32>> = (0..SEQUENCES).map(|s| prompt(s, 11, cfg.vocab)).collect();
    let mut swapped = prompts.clone();
    swapped.swap(0, 1);
    let cache = |n| model.fixed_batched_cache_as(MAX_LEN, n, DType::F32, DType::F32, &FlexDevice);
    let mut single = cache(1);
    let alone = run(&model, &mut single, std::slice::from_ref(&prompts[0]));
    let mut batched = cache(SEQUENCES);
    let together = run(&model, &mut batched, &swapped);
    let row = together[1].clone().slice([0..1, 0..cfg.vocab]);
    assert_ne!(bits(row), bits(alone[1].clone()));
    let row = together[1].clone().slice([1..2, 0..cfg.vocab]);
    assert_eq!(
        bits(row),
        bits(alone[1].clone()),
        "sequence 0's prompt in row 1"
    );
}
