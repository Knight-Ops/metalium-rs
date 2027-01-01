//! No silent attention fallback (`docs/guide/attention.md`): where
//! `burn_tt::attention_partials`' one op refuses a shape for one of its own limits (more than
//! `burn_tt::ATTENTION_MAX_BLOCKS` blocks the card chooses, or a job that does not fit L1), it says so
//! once on standard error (`burn_tt::attention_fallbacks_named`), and on `burn_tt::Tt` the composition
//! run in its place is charged to `burn_tt::ATTENTION_COMPOSED` in the report (and so in a capture's
//! records and the profile), not to its parts' Burn ops.
//!
//! The result is the composition's, bit for bit (`burn_tt::attention_partials_folded`), so this
//! changes no arithmetic.
//!
//! **Negative control:** one block fewer (`ATTENTION_MAX_BLOCKS` chosen blocks) runs the one op:
//! nothing is named, nothing is charged to the composition, and `attention/partials` has the jobs.

use burn::tensor::{Bool, Int, Tensor, TensorData};
use burn_tt::{TileChoice, Tt};
use tt_tests::burn_device::{with_device, Config};

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// `attention_partials` on `Tt` over `nb` blocks of 64 keys (one key/value head, 32 query rows,
/// head dims 32), the card choosing them (every block, in order) where `chosen`: its three results
/// as bits, and the report's jobs charged to the composition and to the one op.
pub fn run(d: &burn_tt::TtDevice, nb: usize, chosen: bool) -> (Vec<Vec<u32>>, u64, u64) {
    let (lb, t, dim) = (64, 32, 32);
    let len = nb * lb;
    let tensor = |shape: [usize; 4], seed| {
        Tensor::<Tt, 4>::from_data(
            TensorData::new(values(seed, shape.iter().product()), shape),
            d,
        )
    };
    let q = tensor([1, 1, t, dim], 1);
    let k = tensor([1, 1, len, dim], 2);
    let v = tensor([1, 1, len, dim], 3);
    let bias = tensor([1, 1, t, len], 4);
    // Each row's causal end near the cache's: the chunk's last rows.
    let masked: Vec<bool> = (0..t * len)
        .map(|i| (i % len) > len - t + i / len)
        .collect();
    let mask = Tensor::<Tt, 4, Bool>::from_data(TensorData::new(masked, [1, 1, t, len]), d);
    let scale = (dim as f64).powf(-0.5);
    let blocks = chosen.then(|| {
        Tensor::<Tt, 2, Int>::from_data(
            TensorData::new((0..nb as i32).collect::<Vec<_>>(), [1, nb]),
            d,
        )
    });
    burn_tt::report_reset();
    let asked = burn_tt::PartialAttention {
        q,
        k,
        v,
        mask,
        bias,
        blocks,
        scale,
        lb,
        t,
    };
    let ys = burn_tt::attention_partials(&asked).expect("on Tt the op is always one custom op");
    let bits: Vec<Vec<u32>> = ys
        .into_iter()
        .map(|y| {
            y.into_data()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        })
        .collect();
    let report = burn_tt::report();
    let jobs = |op| report.op(op).map_or(0, |s| s.jobs);
    let composed = burn_tt::attention_partials_folded(asked);
    let composed: Vec<Vec<u32>> = composed
        .into_iter()
        .map(|y| {
            y.into_data()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        })
        .collect();
    assert_eq!(bits, composed, "{nb} blocks: the composition's bits");
    (
        bits,
        jobs(burn_tt::ATTENTION_COMPOSED),
        jobs("attention/partials"),
    )
}

#[test]
fn a_refused_attention_is_named_and_its_composition_charged() {
    let config = Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    };
    with_device(config, |d| {
        let max = burn_tt::ATTENTION_MAX_BLOCKS;
        // The negative control first: at the limit the one op runs and nothing is named.
        let (_, composed, one_op) = run(&d, max, true);
        let named = burn_tt::attention_fallbacks_named();
        println!("MEASURE {max} blocks: composed jobs {composed}, one-op jobs {one_op}");
        assert!(named.is_empty(), "{max} blocks named: {named:?}");
        assert_eq!(
            composed, 0,
            "{max} blocks: nothing charged to the composition"
        );
        assert!(one_op > 0, "{max} blocks: the one op ran");
        // One block over: named once, its composition charged as one row.
        let (_, composed, one_op) = run(&d, max + 1, true);
        let named = burn_tt::attention_fallbacks_named();
        println!(
            "MEASURE {} blocks: composed jobs {composed}, one-op jobs {one_op}, named {named:?}",
            max + 1
        );
        assert_eq!(named.len(), 1, "named once: {named:?}");
        assert!(
            named[0].contains(&format!("{} chosen key blocks", max + 1)),
            "the reason: {named:?}"
        );
        assert!(
            composed > 0,
            "the composition charged to {}",
            burn_tt::ATTENTION_COMPOSED
        );
        // Again: the same refusal is not said twice.
        let _ = run(&d, max + 1, true);
        assert_eq!(burn_tt::attention_fallbacks_named().len(), 1);
    });
}
