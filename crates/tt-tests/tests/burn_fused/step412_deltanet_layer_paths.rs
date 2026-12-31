//! A Gated DeltaNet layer's prompt-chunk path on the card is its composition, bit for bit, over
//! chunks carried one into the next: the q/k norms and the gated norm as grouped norms over the
//! projection's token-major rows (`burn_tt::rms_norm_grouped`; the rule's operands head-major as
//! views), and the short convolution as one op (`burn_tt::causal_conv`, the window never built,
//! the state advanced in place), against the same layer with its norms per head, the heads as
//! rows (`GatedDeltaNet::heads_as_rows`), and the convolution composed (`burn_tt::set_causal_conv`
//! and `burn_tt::set_conv_one_op` off).
//!
//! The claim: at Qwen4's head dims (128) with grouped key heads, on `TtBackend`, the layer's
//! output, its convolution inputs (the carried conv state) and its recurrent state are the
//! composition's, every bit, after every chunk of each run. The last chunk of each run is padded
//! (rows past `fed` decay 1 and write 0; the convolution keeps the inputs that end at row `fed -
//! 1`): fed 64 of 96 (a prompt's last chunk short of the chunk, in whole blocks), 40 of 64 and 33
//! of 96 (short of a block); and a chunk of 40 rows (not whole blocks) sits between whole ones.
//! The fast path is shown to run (the grouped norms' count moves on it and not on the other). One
//! layer of a few dimensions on the simulator: an op-sized check, not a model workload.
//!
//! **Negative control:** the fast path's state with two value heads of different key heads
//! exchanged is not the composition's: a head read from the wrong key head would be caught.

use burn::tensor::{Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::qwen35::{GateActivation, GatedDeltaNet, Qwen35Config};
use tt_tests::burn_device::{with_device, Config};

const CFG: Qwen35Config = Qwen35Config {
    hidden: 64,
    heads: 2,
    kv_heads: 1,
    head_dim: 32,
    rotary_dim: 16,
    rope_theta: 10_000.0,
    linear_k_heads: 2,
    linear_k_dim: 128,
    linear_v_heads: 4,
    linear_v_dim: 128,
    conv_kernel: 4,
    full_every: 2,
    ff: 64,
    vocab: 64,
    layers: 1,
    model_layers: 1,
    eps: 1e-6,
    tied_head: false,
    output_gate: GateActivation::Sigmoid,
};

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Config::default()
    }
}

/// A deterministic stream in `[-1, 1)`.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn tensor<const D: usize>(
    shape: [usize; D],
    seed: u64,
    d: &burn_tt::TtDevice,
) -> Tensor<TtBackend, D> {
    let n = shape.iter().product();
    Tensor::from_data(TensorData::new(values(n, seed), shape), d)
}

fn bits<const D: usize>(t: Tensor<TtBackend, D>) -> Vec<u32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Each chunk's output, convolution inputs and state, in order, from the same starting state.
fn run(
    net: &GatedDeltaNet<TtBackend>,
    chunks: &[(usize, usize)],
    d: &burn_tt::TtDevice,
) -> Vec<Vec<u32>> {
    let conv_dim =
        2 * CFG.linear_k_heads * CFG.linear_k_dim + CFG.linear_v_heads * CFG.linear_v_dim;
    let mut conv = tensor([1, CFG.conv_kernel - 1, conv_dim], 1, d);
    let mut s = tensor(
        [1, CFG.linear_v_heads, CFG.linear_k_dim, CFG.linear_v_dim],
        2,
        d,
    )
    .mul_scalar(0.1);
    let mut seen = Vec::new();
    for (i, &(t, fed)) in chunks.iter().enumerate() {
        let x = tensor([1, t, CFG.hidden], 10 + i as u64, d);
        let y = net.chunk_for_gate(&CFG, x, &mut conv, &mut s, fed);
        seen.push(bits(y));
        seen.push(bits(conv.clone()));
        seen.push(bits(s.clone()));
    }
    seen
}

/// The composition's path: norms per head and the convolution composed, then put back.
fn composed(
    net: &GatedDeltaNet<TtBackend>,
    chunks: &[(usize, usize)],
    d: &burn_tt::TtDevice,
) -> Vec<Vec<u32>> {
    burn_tt::set_causal_conv(false);
    burn_tt::set_conv_one_op(false);
    let seen = run(&net.clone().heads_as_rows(), chunks, d);
    burn_tt::set_causal_conv(true);
    burn_tt::set_conv_one_op(true);
    seen
}

#[test]
fn a_prompt_chunk_s_fast_path_is_its_composition_bit_for_bit_with_carried_state() {
    with_device(config(), |d| {
        let net = GatedDeltaNet::<TtBackend>::random_prepared(&CFG, &d);
        // The last chunk fed short of the chunk in whole blocks (64 of 96) and short of a block
        // (40 of 64, 33 of 96).
        for chunks in [
            &[(64, 64), (64, 40)][..],
            &[(32, 32), (40, 40), (96, 33)][..],
            &[(96, 96), (96, 64)][..],
        ] {
            let before = burn_tt::rms_norm_grouped_count();
            let want = composed(&net, chunks, &d);
            assert_eq!(
                burn_tt::rms_norm_grouped_count(),
                before,
                "chunks {chunks:?}: the composition ran a grouped norm"
            );
            let got = run(&net, chunks, &d);
            assert!(
                burn_tt::rms_norm_grouped_count() > before,
                "chunks {chunks:?}: the fast path ran no grouped norm"
            );
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                let what = ["output", "convolution inputs", "state"][i % 3];
                assert_eq!(a, b, "chunks {chunks:?}: chunk {}'s {what}", i / 3);
            }
            // Control: value heads 0 and 2 (key heads 0 and 1) exchanged in the first chunk's
            // state (`[1, vh, kd, vd]`, a head `kd vd` values).
            let size = CFG.linear_k_dim * CFG.linear_v_dim;
            let mut swapped = got[2].clone();
            let (h0, h2) = (
                swapped[..size].to_vec(),
                swapped[2 * size..3 * size].to_vec(),
            );
            swapped[..size].copy_from_slice(&h2);
            swapped[2 * size..3 * size].copy_from_slice(&h0);
            assert_ne!(
                swapped, want[2],
                "chunks {chunks:?}: two heads' states exchanged pass"
            );
        }
    });
}
