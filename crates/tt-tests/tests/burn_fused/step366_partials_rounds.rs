//! The flash op's block part reads a block of keys and values once a job (`tt_kernels::attention::
//! attention_partials`, `docs/guide/attention.md`): the items that read one block go in
//! one job of up to `PARTIALS_MAX_ROUNDS` rounds, the first reading the block, the rest finding it in
//! its slots. Qwen4's 1,024-row chunk read each 256-key block 256 times a key/value head (screen
//! `1797872768`, read-bound).
//!
//! **Bit for bit one round a job** (`tt_kernels::attention::probe_partials_rounds(Some(1))`, every
//! item its own job, as before): chunks of whole tile rows and of a head's rows, F32 keys, a block
//! every row masks, and blocks the card chooses (a sliding window's index), against fewer jobs (the
//! rounds reached: jobs under the items). And bit for bit the composition (`set_attention_rows(false)`).
//!
//! **Negative control** (run by hand, 2026-12-21, on main `d3e16b1a`): with the block left out of
//! the grouping key (any `rounds` items in order a job, its later rounds computing on the first
//! round's block), both tests fail on their first case's bits ("rounds against one round a job").

use burn::tensor::{Bool, Int, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::attention_sinks::{attention_sinks_flash, attention_sinks_window};
use tt_tests::burn_device::{assert_native_model, with_device, Config};
use tt_tests::compare::bits_of;

use crate::sink_support;
use sink_support::{case, Case};

/// The attention's bits and the op's jobs (`probe_partials_last`), `rounds` a job (`None`: the
/// op's own rule), composed where `one_op` is off; over the chosen `blocks` where given.
fn run(
    c: &Case,
    one_op: bool,
    rounds: Option<usize>,
    blocks: Option<&Tensor<TtBackend, 2, Int>>,
) -> (Vec<u32>, u64) {
    burn_tt::set_attention_rows(one_op);
    tt_kernels::attention::probe_partials_rounds(rounds);
    let call = || match blocks {
        None => attention_sinks_flash(c.reads()),
        Some(b) => attention_sinks_window(c.reads(), b.clone()),
    };
    let _ = bits_of(call());
    let (out, report) = burn_tt::with_report(call);
    // Read before the probes are cleared: the device's thread builds the op's jobs after the call.
    let out = bits_of(out);
    let jobs = tt_kernels::attention::probe_partials_last().1 as u64;
    burn_tt::set_attention_rows(true);
    tt_kernels::attention::probe_partials_rounds(None);
    assert_native_model(&report);
    let ran = report.op("attention/partials").map_or(0, |s| s.jobs);
    assert!(
        !one_op || ran > 0,
        "{}: the op did not run as one op: {:?}",
        c.what,
        burn_tt::attention_fallbacks_named()
    );
    (out, jobs)
}

/// Two units: a chunk's items leave each several rounds a job.
fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(2)),
        ..Config::default()
    }
}

fn same_bits_fewer_jobs(c: &Case, blocks: Option<&Tensor<TtBackend, 2, Int>>) {
    let (one, one_jobs) = run(c, true, Some(1), blocks);
    let (many, jobs) = run(c, true, None, blocks);
    assert_eq!(many, one, "{}: rounds against one round a job", c.what);
    assert!(
        jobs < one_jobs,
        "{}: {jobs} jobs with rounds, {one_jobs} without: no rounds reached",
        c.what
    );
    let (composed, _) = run(c, false, None, blocks);
    assert_eq!(many, composed, "{}: against the composition", c.what);
}

#[test]
fn a_chunks_rows_read_each_key_block_once_a_job() {
    with_device(config(), |d| {
        // Whole tile rows a job: 8 query heads over 2, a 128-row chunk, 512 positions (blocks of
        // 256 or fewer), its last block masked for every row.
        let c = case(&d, 8, 2, 32, 512, 128, [0, 384], 11, false);
        same_bits_fewer_jobs(&c, None);
        // Face rows (rows not whole tiles), a query head's rows a job where a key/value head's do
        // not fit one list: 20 rows, eight heads over two, blocks of 64 (192 positions).
        let c = case(&d, 8, 2, 32, 192, 20, [16, 192], 13, false);
        same_bits_fewer_jobs(&c, None);
    });
}

#[test]
fn chosen_blocks_are_read_once_a_job() {
    with_device(config(), |d| {
        // Four blocks of 256 (1,024 positions), the window's two read through the index.
        let c0 = case(&d, 8, 2, 32, 1024, 64, [256, 768], 17, false);
        let b = tt_models::attention_sinks::flash_block(1024);
        let window = [1usize, 2];
        let blocks = Tensor::<TtBackend, 2, Int>::from_data(
            TensorData::new(window.iter().map(|&x| x as i32).collect::<Vec<_>>(), [1, 2]),
            &d,
        );
        let cols = |x: Tensor<TtBackend, 4>| {
            Tensor::cat(
                window
                    .iter()
                    .map(|&j| x.clone().narrow(3, j * b, b))
                    .collect(),
                3,
            )
        };
        let cb = |x: Tensor<TtBackend, 4, Bool>| {
            Tensor::cat(
                window
                    .iter()
                    .map(|&j| x.clone().narrow(3, j * b, b))
                    .collect(),
                3,
            )
        };
        let c = Case {
            what: format!("{} through an index of 2 blocks", c0.what),
            mask: cb(c0.mask.clone()),
            bias: cols(c0.bias.clone()),
            ..c0
        };
        same_bits_fewer_jobs(&c, Some(&blocks));
    });
}
