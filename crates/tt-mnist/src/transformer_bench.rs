//! `--model transformer`: the small Burn transformer of `tt_mnist::transformer`, timed beside burn-flex.

use std::time::Duration;

use burn::backend::Autodiff;
use burn::tensor::TensorData;
use burn_flex::{Flex, FlexDevice};
use burn_tt::{detach, Tt, TtBackend};
use tt_mnist::dp::{EthReducer, Fold, Link, TtReducer};
use tt_mnist::transformer as tf;

use crate::cli::{Args, DataParallel, Training};
use crate::train_dp::Cards;
use crate::{open_card, print_calls};

/// `--model transformer`: the same steps on the card and on burn-flex, from
/// the same weights, and what burn-tt ran where.
pub(super) fn transformer_benchmark(a: &Args) -> Result<(), String> {
    let steps = a.steps.map_or(50, |s| s.max(2));
    println!(
        "tt-mnist --model transformer: vocab {}, d_model {}, d_ff {}, {} heads, {} layer, \
         batch {} x seq {}, SGD lr {}",
        tf::VOCAB,
        tf::D_MODEL,
        tf::D_FF,
        tf::HEADS,
        tf::LAYERS,
        tf::BATCH,
        tf::SEQ,
        tf::LR
    );
    let weights = tf::init(59);
    if let Some(dp) = &a.data_parallel {
        return transformer_data_parallel(a, dp, &weights, steps);
    }
    let device = open_card(a)?;
    let before = burn_tt::tensor_traffic();
    let calls = burn_tt::device_time();
    let (card, report) = if let Training::Traced(_) = a.training {
        println!("training with hardware trace (step 0 capture, subsequent steps replayed):");
        let run = match a.fusion {
            true => tf::train_traced::<Autodiff<Tt>>(&weights, steps, &device),
            false => tf::train_traced::<Autodiff<TtBackend>>(&weights, steps, &device),
        };
        let run = run.map_err(|e| format!("traced transformer training failed: {e}"))?;
        (run, burn_tt::Report::default())
    } else {
        burn_tt::with_report(|| match a.fusion {
            true => tf::train::<Autodiff<Tt>>(&weights, steps, &device),
            false => tf::train::<Autodiff<TtBackend>>(&weights, steps, &device),
        })
    };
    let card_wall: Duration = card.times.iter().sum();
    let moved = burn_tt::tensor_traffic() - before;
    let _ = detach(device);
    let host = tf::train::<Autodiff<Flex>>(&weights, steps, &FlexDevice);

    let ms = |d: Option<Duration>| d.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    let (c, h) = (ms(card.steady()), ms(host.steady()));
    println!("\n{steps} training steps, time per step after the first:");
    println!(
        "  burn-tt (card)     {c:8.2} ms/step   first step {:.2} ms",
        ms(card.times.first().copied())
    );
    println!(
        "  burn-flex (host)   {h:8.2} ms/step   first step {:.2} ms",
        ms(host.times.first().copied())
    );
    println!("  card / host        {:8.2}x", c / h);
    print_calls(&calls, card_wall, steps, "step");
    println!(
        "  loss               card {:.4} -> {:.4}, host {:.4} -> {:.4}",
        card.losses[0],
        card.losses[steps - 1],
        host.losses[0],
        host.losses[steps - 1]
    );
    println!(
        "  tensor data over PCIe   {:.2} MB up, {:.2} MB down ({:.1} KB a step)",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6,
        (moved.uploaded + moved.downloaded) as f64 / 1e3 / steps as f64
    );
    println!("\nburn-tt per op, whole run (tt: native implementation; unsupported: required method without an implementation):");
    print!("{report}");
    Ok(())
}

/// `--model transformer --data-parallel 0,1`: a replica on each card, rank `r` training step
/// `s * n + r`'s batch, against one card's time a step and the burn-flex data-parallel oracle.
fn transformer_data_parallel(
    a: &Args,
    dp: &DataParallel,
    weights: &[TensorData],
    steps: usize,
) -> Result<(), String> {
    let cards = Cards::open(dp)?;
    let n = dp.cards.len();
    println!(
        "data-parallel over cards {:?}: {} sequences a card a step ({} a step), {}:",
        dp.cards,
        tf::BATCH,
        n * tf::BATCH,
        match (a.training, dp.link) {
            (Training::Traced(_), Link::Ethernet) =>
                "traced, one trace a card, the all-reduce over Ethernet",
            (Training::Traced(_), Link::Host) =>
                "traced, two traces a card, the all-reduce host-staged",
            (Training::Eager, Link::Ethernet) => "eager, the all-reduce over Ethernet",
            (Training::Eager, Link::Host) => "eager, the all-reduce host-staged",
        }
    );
    let before = burn_tt::tensor_traffic();
    type Card = Autodiff<TtBackend>;
    let devices = &cards.devices;
    let card = match (a.training, dp.link) {
        (Training::Traced(_), link) => {
            tf::train_dp_traced::<Card>(weights, steps, devices, link)
                .map_err(|e| format!("traced data-parallel transformer training failed: {e}"))?
        }
        (Training::Eager, Link::Ethernet) => {
            tf::train_dp::<Card, _>(weights, steps, devices, &EthReducer)
        }
        (Training::Eager, Link::Host) => {
            tf::train_dp::<Card, _>(weights, steps, devices, &TtReducer)
        }
    };
    let moved = burn_tt::tensor_traffic() - before;
    cards.close();
    let host = tf::train_dp::<Autodiff<Flex>, _>(weights, steps, &vec![FlexDevice; n], &Fold);
    let ms = |d: Option<Duration>| d.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    let (c, h) = (ms(card.steady()), ms(host.steady()));
    println!("\n{steps} data-parallel steps, time per step after the first:");
    println!(
        "  burn-tt ({n} cards)   {c:8.2} ms/step   first step {:.2} ms   {:.0} sequences/s",
        ms(card.times.first().copied()),
        (n * tf::BATCH) as f64 / (c / 1e3)
    );
    println!("  burn-flex (host)    {h:8.2} ms/step (the same data-parallel steps)");
    println!(
        "  loss (rank 0)       cards {:.4} -> {:.4}, burn-flex {:.4} -> {:.4}",
        card.losses[0],
        card.losses[steps - 1],
        host.losses[0],
        host.losses[steps - 1]
    );
    println!(
        "  tensor data over PCIe   {:.2} MB up, {:.2} MB down ({:.1} KB a step)",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6,
        (moved.uploaded + moved.downloaded) as f64 / 1e3 / steps as f64
    );
    Ok(())
}
