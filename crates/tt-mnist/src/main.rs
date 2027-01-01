//! `tt-mnist`: train a small neural network on MNIST, in pure Rust, on a
//! Tenstorrent Blackhole card -- one self-contained binary.
//!
//! Everything it needs is inside it: the dataset (compressed, `build.rs`), the
//! firmware for the card's RISC-V cores (`tt-firmware-images`), and the whole
//! stack between Burn and the hardware (`burn-tt` -> `tt-kernels` ->
//! `tt-device` -> `tt-kmd`). What the machine needs is the card and
//! Tenstorrent's kernel driver (`tt-kmd`, ioctl API 2); no Python, no C++, no
//! TT-Metalium.
//!
//! The model is Burn's own `nn::Linear` layers with a ReLU between, trained by
//! Burn's autodiff and SGD. On the card: every matmul (forward and backward),
//! the bias adds, the ReLU and its gradient, the bias-gradient sums and the
//! SGD updates, with the dataset, weights and activations resident in the
//! card's GDDR6. Cross-entropy and its backward pass use native kernels.
//!
//! ```text
//! tt-mnist [--card N | --cards 0,1] [--tiles T] [--epochs E] [--steps S] [--host]
//! ```

#![forbid(unsafe_code)]

use std::time::{Duration, Instant};

use burn::backend::Autodiff;
use burn_flex::{Flex, FlexDevice};
use burn_tt::{detach, TensorTraffic, TileChoice, Topology, TtBackend, TtConfig, TtDevice};

mod cli;
mod dataset;
mod infer;
mod model;
mod train;
mod train_dp;
mod train_traced;
mod transformer_bench;

use cli::{Args, Batches, Inference, Model, Training, Update};
use dataset::Split;
use infer::{infer, infer_traced, print_infer};
use model::Init;
use train::{train, Job};
use train_dp::data_parallel;
use train_traced::train_traced;
use transformer_bench::transformer_benchmark;

const PIXELS: usize = 28 * 28;
const CLASSES: usize = 10;
const BATCH: usize = 64;
/// SGD's learning rate, and the one that Adam's falls from (`--adam`).
const LR: f64 = 0.1;
const ADAM_LR: f64 = 1e-3;

fn main() {
    let a = cli::parse(std::env::args().skip(1)).unwrap_or_else(|e| fail(&e, 2));
    let done = match a.model {
        Model::Transformer => transformer_benchmark(&a),
        Model::Mlp | Model::Cnn => mnist(&a),
    };
    done.unwrap_or_else(|e| fail(&e, 1));
}

fn fail(why: &str, code: i32) -> ! {
    eprintln!("{why}");
    std::process::exit(code)
}

/// `--model mnist` and `--model cnn`.
fn mnist(a: &Args) -> Result<(), String> {
    print_model(a);
    let t0 = Instant::now();
    let (train, test) = dataset::mnist();
    println!(
        "  data     {} training / {} test images, embedded ({:.2?} to unpack)\n",
        train.n,
        test.n,
        t0.elapsed()
    );
    let init = match a.model {
        Model::Cnn => Init::cnn(a.dtype),
        Model::Mlp | Model::Transformer => Init::mlp(&a.hidden, a.activation, a.dtype),
    };
    println!(
        "  storage  {:?}; matrix accumulation and loss F32",
        init.dtype
    );
    let job = Job {
        train: &train,
        test: &test,
        init: &init,
        epochs: a.epochs,
        steps: a.steps,
        update: a.update,
    };
    match (&a.data_parallel, &a.infer) {
        (Some(dp), _) => data_parallel(a, dp, &job),
        (None, Some(how)) => infer_on_card(a, how, &test, &init),
        (None, None) => train_on_card(a, &job),
    }
}

/// What runs and where.
fn print_model(a: &Args) {
    let device = describe(&a.topology);
    let update = match a.update {
        Update::Sgd => format!("SGD lr {LR}"),
        Update::Adam => format!("Adam lr {ADAM_LR} falling to 0"),
    };
    if a.model == Model::Cnn {
        println!("tt-mnist: CNN, Conv2D 1→8 (5×5, stride 4), ReLU, AvgPool 2×2, Linear 72→10 ({} parameters), {update}, batch {BATCH}", tt_mnist::cnn::PARAMETERS);
        println!("  device   {device}");
        return;
    }
    let sizes = [&[PIXELS], &a.hidden[..], &[CLASSES]].concat();
    let parameters: usize = sizes.windows(2).map(|w| w[0] * w[1] + w[1]).sum();
    println!(
        "tt-mnist: a {} network ({parameters} parameters) learning MNIST, in Rust, on Tenstorrent Blackhole",
        joined(&sizes, "-")
    );
    println!("  device   {device}");
    println!(
        "  model    Burn nn::Linear x{} + {}, cross-entropy, {update}, batch {BATCH}",
        a.hidden.len() + 1,
        a.activation.name()
    );
}

fn describe(topology: &Topology) -> String {
    match topology {
        Topology::Single { card, tile } => {
            let tiles = match tile {
                TileChoice::Count(n) => format!("{n} Tensix tiles"),
                TileChoice::All => "every Tensix tile".into(),
                TileChoice::Rect { cols, rows } => {
                    format!("a {rows} x {cols} rectangle of Tensix tiles")
                }
                _ => "one Tensix tile".into(),
            };
            format!("/dev/tenstorrent/{card}, {tiles}, tensors resident in GDDR6")
        }
        Topology::TensorParallel { cards } => format!(
            "/dev/tenstorrent/{{{}}}, tensor parallel over Ethernet",
            joined(cards, ",")
        ),
        Topology::Cards { cards, .. } => format!(
            "/dev/tenstorrent/{{{}}}, matmuls sharded across the cards over Ethernet",
            joined(cards, ",")
        ),
    }
}

fn joined(numbers: &[impl ToString], by: &str) -> String {
    let each: Vec<String> = numbers.iter().map(ToString::to_string).collect();
    each.join(by)
}

/// The one device of a run that is not data-parallel, opened as the flags say.
fn open_card(a: &Args) -> Result<TtDevice, String> {
    let device = TtDevice::new(0);
    burn_tt::init(device, TtConfig::default().topology(a.topology.clone()))
        .map_err(|e| format!("could not open the card: {e}"))?;
    Ok(device)
}

/// `--infer`: the forward pass over the test set on the card, and with `--host` on burn-flex.
fn infer_on_card(a: &Args, how: &Inference, test: &Split, init: &Init) -> Result<(), String> {
    let device = open_card(a)?;
    println!(
        "inference only, batch {}, {} passes over the test set:",
        how.batch, how.passes
    );
    let before = burn_tt::tensor_traffic();
    let r = match (how.traced, a.fusion) {
        (true, fusion) => infer_traced(test, init, how, &device, fusion)?,
        (false, true) => infer::<burn_tt::Tt>(test, init, how, &device),
        (false, false) => infer::<TtBackend>(test, init, how, &device),
    };
    let moved = burn_tt::tensor_traffic() - before;
    let _ = detach(device);
    println!("\non the card:");
    print_infer(&r, how.batch);
    print_calls(&r.calls, r.first + r.rest, r.batches, "batch");
    if a.fusion {
        print_fused();
    }
    print_traffic(moved, "the test set");
    if a.host {
        println!("\non the host CPU (burn-flex), same model:");
        print_infer(&infer::<Flex>(test, init, how, &FlexDevice), how.batch);
    }
    Ok(())
}

/// Training on one device, traced or op by op, and with `--host` the same on burn-flex.
fn train_on_card(a: &Args, job: &Job<'_>) -> Result<(), String> {
    let device = open_card(a)?;
    let before = burn_tt::tensor_traffic();
    let report = |step: usize, loss: f32| println!("  step {step:>5}   loss {loss:.4}");
    let card = match (a.training, a.fusion) {
        (Training::Traced(batches), fusion) => {
            println!(
                "training with hardware trace (one of the first steps captured, the rest replayed){}:",
                match batches {
                    Batches::Resident =>
                        ", each batch selected on the card from the resident training set",
                    Batches::Written => "",
                }
            );
            match fusion {
                true => train_traced::<Autodiff<burn_tt::Tt>>(job, &device, batches, report)?,
                false => train_traced::<Autodiff<TtBackend>>(job, &device, batches, report)?,
            }
        }
        (Training::Eager, true) => train::<Autodiff<burn_tt::Tt>>(job, &device, report),
        (Training::Eager, false) => train::<Autodiff<TtBackend>>(job, &device, report),
    };
    let moved = burn_tt::tensor_traffic() - before;
    let _ = detach(device);

    println!("\non the card:");
    if a.fusion {
        print_fused();
    }
    println!(
        "  model and {} images uploaded once       {:.2?}",
        job.samples(BATCH),
        card.preload
    );
    card.print_steps();
    print_calls(&card.calls, card.train, card.steps.max(1), "step");
    card.print_loss("loss");
    card.print_accuracy();
    print_traffic(moved, "the dataset");

    if a.host {
        println!("\non the host CPU (burn-flex), same model, same initial weights:");
        let host = train::<Autodiff<Flex>>(job, &FlexDevice, |_, _| {});
        host.print_steps();
        host.print_accuracy();
        let same = card
            .losses
            .iter()
            .zip(&host.losses)
            .filter(|(c, h)| (c.1 - h.1).abs() <= 1e-3 * h.1.abs().max(1.0))
            .count();
        println!(
            "  loss curves agree to 0.1% at {same} of {} checkpoints",
            card.losses.len().min(host.losses.len())
        );
    }
    Ok(())
}

/// What `--fusion` ran fused.
fn print_fused() {
    println!(
        "  kernel fusion:                            {} add_relu, {} relu executed on device",
        burn_tt::fused_add_relu_count(),
        burn_tt::fused_relu_count()
    );
}

/// The tensor data a run moved, `with` its images.
fn print_traffic(moved: TensorTraffic, with: &str) {
    println!(
        "  tensor data over PCIe, whole run          {:.1} MB up (incl. {with}), {:.2} MB down",
        moved.uploaded as f64 / 1e6,
        moved.downloaded as f64 / 1e6
    );
}

/// Where the host's time went: each kind of device call burn-tt made, timed
/// on the caller's side (the server's queue, the session's work and the wait
/// for the card included), per `per` units of work, and what was left outside
/// every call -- Burn itself and the host's own ops.
fn print_calls(before: &[(&'static str, u64, Duration)], wall: Duration, per: usize, unit: &str) {
    let now = burn_tt::device_time();
    let mut inside = Duration::ZERO;
    println!("  where the time went, per {unit} (caller's side):");
    for (k, n, d) in &now {
        let (n0, d0) = before
            .iter()
            .find(|(b, ..)| b == k)
            .map_or((0, Duration::ZERO), |(_, n, d)| (*n, *d));
        let (n, d) = (n - n0, *d - d0);
        if n == 0 {
            continue;
        }
        inside += d;
        println!(
            "    {k:<14} {:>6.1} calls {:>8.1} us  ({:.1} us a call)",
            n as f64 / per as f64,
            d.as_secs_f64() * 1e6 / per as f64,
            d.as_secs_f64() * 1e6 / n as f64
        );
    }
    println!(
        "    {:<14} {:>15.1} us",
        "outside calls",
        wall.saturating_sub(inside).as_secs_f64() * 1e6 / per as f64
    );
}
