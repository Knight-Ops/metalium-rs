//! The command line: the flags as they are typed ([`Flags`]) and the run they ask for ([`Args`]).

use burn::tensor::DType;
use burn_tt::{TileChoice, Topology};
use tt_mnist::dp::Link;

use crate::model::Act;
use crate::BATCH;

/// `--model`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Model {
    Mlp,
    Cnn,
    /// The general-model benchmark instead of MNIST.
    Transformer,
}

/// What the weights are updated by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Update {
    /// Plain SGD at a fixed rate.
    Sgd,
    /// `--adam`: Adam, its rate falling to nothing over the run.
    Adam,
}

/// How a training step runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Training {
    /// Op by op.
    Eager,
    /// From a hardware trace: the first steps op by op, one captured, the steps after it replayed.
    Traced(Batches),
}

/// What a replayed step is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Batches {
    /// The batch itself.
    Written,
    /// `--resident-data`: its rows' numbers in the training set kept on the card
    /// (`burn_tt::resident`).
    Resident,
}

/// `--infer`: the forward pass alone, no training.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Inference {
    /// `--trace`: each batch a replay of a captured trace.
    pub(super) traced: bool,
    pub(super) batch: usize,
    pub(super) passes: usize,
}

/// `--data-parallel`: one replica a card, each its own batch, gradients all-reduced over `link`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DataParallel {
    /// At least two, all different; exactly two over Ethernet.
    pub(super) cards: Vec<u16>,
    /// What each of them computes on.
    pub(super) tiles: TileChoice,
    pub(super) link: Link,
}

/// A run, its flags checked against each other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Args {
    pub(super) model: Model,
    /// The one device of a run that is not data-parallel.
    pub(super) topology: Topology,
    pub(super) data_parallel: Option<DataParallel>,
    pub(super) infer: Option<Inference>,
    pub(super) training: Training,
    pub(super) epochs: usize,
    /// `--steps`: stop after so many.
    pub(super) steps: Option<usize>,
    /// `--host`: the same on burn-flex, for comparison.
    pub(super) host: bool,
    /// `--fusion`: enable Burn kernel fusion on device.
    pub(super) fusion: bool,
    /// What MNIST's weights and activations are stored in.
    pub(super) dtype: DType,
    /// The MLP's hidden layer sizes.
    pub(super) hidden: Vec<usize>,
    pub(super) activation: Act,
    pub(super) update: Update,
}

const USAGE: &str = "\
usage: tt-mnist [--card N | --cards 0,1 | --data-parallel 0,1] [--tiles T] [--epochs E] [--steps S] [--host] [--activation A]
       tt-mnist --infer [--trace] [--batch B] [--passes P] [--card N | --cards 0,1] [--tiles T] [--host]
       tt-mnist --model transformer [--steps S] [--card N] [--tiles T] [--eager]

  --card N      train on /dev/tenstorrent/N (default 0)
  --cards 0,1   several cabled cards, matmuls sharded over Ethernet
  --tiles T     compute on T Tensix tiles of the card, or `all` (the default)
  --epochs E    passes over the 60 000 training images (default 1)
  --steps S     stop after S steps
  --host        also train on the host CPU (burn-flex), for comparison
  --bf16        store MNIST weights and activations in BF16 (single card);
                matrix accumulation, loss and trace input/output remain F32
  --adam        train MNIST with Adam, its learning rate falling linearly from 0.001 to 0 over the run,
                instead of with SGD at 0.1: numbers that change from step to step, which a trace takes
                as inputs (one device, not --data-parallel)
  --hidden H    hidden layer sizes, comma-separated (default 512,256: 784-512-256-10, 535k params)
  --eager       train op by op instead of with a hardware trace (the trace, which captures one of
                the first steps and replays the rest, is the default on one card without --fusion)
  --train-trace train with a hardware trace (the default where it applies)
  --fusion      enable Burn kernel fusion on device
  --data-parallel 0,1
                data-parallel training: a model replica on each card, each training its own
                batch of 64, gradients averaged across the cards in card order (host-staged
                all-reduce, burn_tt::distributed); traced (two traces a card) unless --eager.
                With --host, the same data-parallel steps on burn-flex
  --resident-data
                traced MNIST training reads each batch from the training set kept on the card
                (uploaded once, ~200 MB a card, bounded by 512 MiB), a step writing row indices
                instead of the batch (burn_tt::resident)
  --ethernet    with --data-parallel on two cards: the all-reduce over the cards' Ethernet
                (each gradient copied card to card as its tiles, no host), and traced as one
                trace a card
  --infer       benchmark inference alone: no training, the forward pass over
                the test set (untrained weights), so it profiles on its own
                (`TT_PROFILE`)
  --trace       with --infer: capture the forward pass once as a trace and
                replay it for every batch, each batch written from the host
  --batch B     inference batch size (default 64)
  --passes P    rounds over the test set (default 3)
  --activation A  the hidden layer's activation: relu (default), leaky-relu,
                gelu, tanh, sigmoid, silu, hard-sigmoid
  --model M     mnist (default), cnn (Conv2D/ReLU/AvgPool/Linear), or transformer: a small Burn transformer
                (embedding, pre-norm encoder layer, Linear head) trained S
                steps (default 50) on the card and on burn-flex, with the
                time per step of each and burn-tt's per-op report";

/// The flags as given, before any is weighed against another.
struct Flags {
    model: Model,
    topology: Topology,
    tiles: Option<TileChoice>,
    data_parallel: Option<Vec<u16>>,
    ethernet: bool,
    infer: bool,
    trace: bool,
    batch: usize,
    passes: usize,
    /// `--train-trace` or `--eager`, the last one given.
    train_trace: Option<bool>,
    resident: bool,
    epochs: usize,
    steps: Option<usize>,
    host: bool,
    fusion: bool,
    bf16: bool,
    hidden: Vec<usize>,
    activation: Act,
    adam: bool,
}

impl Default for Flags {
    fn default() -> Self {
        Self {
            model: Model::Mlp,
            topology: Topology::single(0),
            tiles: None,
            data_parallel: None,
            ethernet: false,
            infer: false,
            trace: false,
            batch: BATCH,
            passes: 3,
            train_trace: None,
            resident: false,
            epochs: 1,
            steps: None,
            host: false,
            fusion: false,
            bf16: false,
            hidden: vec![512, 256],
            activation: Act::Relu,
            adam: false,
        }
    }
}

/// The run `args` (without the program's name) ask for. The error is what to print, `--help`'s
/// included.
pub(super) fn parse(args: impl Iterator<Item = String>) -> Result<Args, String> {
    Flags::read(args)?.run()
}

impl Flags {
    fn read(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut f = Self::default();
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .ok_or_else(|| format!("{arg} needs a value\n\n{USAGE}"))
            };
            let number = |v: String| {
                v.parse::<usize>()
                    .map_err(|_| format!("{arg} {v}: not a number"))
            };
            match arg.as_str() {
                "--card" => {
                    let v = value()?;
                    let card = v.parse().map_err(|_| format!("--card {v}: not a number"))?;
                    f.topology = Topology::single(card);
                }
                "--cards" => f.topology = Topology::parse(&value()?).map_err(|e| e.to_string())?,
                "--tiles" => {
                    f.tiles = Some(burn_tt::parse_tiles(&value()?).map_err(|e| e.to_string())?);
                }
                "--epochs" => f.epochs = number(value()?)?,
                "--steps" => f.steps = Some(number(value()?)?),
                "--host" => f.host = true,
                "--bf16" => f.bf16 = true,
                "--adam" => f.adam = true,
                "--hidden" => f.hidden = hidden(&value()?)?,
                "--data-parallel" => f.data_parallel = Some(distinct_cards(&value()?)?),
                "--ethernet" => f.ethernet = true,
                "--resident-data" => f.resident = true,
                "--train-trace" => f.train_trace = Some(true),
                "--eager" => f.train_trace = Some(false),
                "--fusion" => f.fusion = true,
                "--infer" => f.infer = true,
                "--trace" => f.trace = true,
                "--batch" => f.batch = number(value()?)?,
                "--passes" => f.passes = number(value()?)?,
                "--activation" => {
                    let v = value()?;
                    f.activation = Act::named(&v).ok_or_else(|| {
                        format!("--activation {v}: not one of the choices\n\n{USAGE}")
                    })?;
                }
                "--model" => {
                    f.model = match value()?.as_str() {
                        "mnist" => Model::Mlp,
                        "cnn" => Model::Cnn,
                        "transformer" => Model::Transformer,
                        v => {
                            return Err(format!(
                                "--model {v}: not mnist, cnn or transformer\n\n{USAGE}"
                            ))
                        }
                    }
                }
                "-h" | "--help" => return Err(USAGE.into()),
                other => return Err(format!("unknown argument {other}\n\n{USAGE}")),
            }
        }
        Ok(f)
    }

    /// The run they ask for together.
    fn run(self) -> Result<Args, String> {
        if self.batch == 0 || self.batch > 10_000 || self.passes == 0 {
            return Err(format!(
                "--batch must be 1..=10000 and --passes at least 1\n\n{USAGE}"
            ));
        }
        let topology = match self.tiles {
            Some(t) => self.topology.on_tiles(t).map_err(|e| e.to_string())?,
            None => self.topology,
        };
        if self.bf16
            && (self.model == Model::Transformer || matches!(topology, Topology::Cards { .. }))
        {
            return Err("--bf16 currently requires MNIST execution on one card".into());
        }
        let cards = self.data_parallel.as_ref().map(Vec::len);
        if self.adam && (self.model == Model::Transformer || self.infer || cards.is_some()) {
            return Err(
                "--adam trains MNIST on one device: no --model transformer, --infer or --data-parallel"
                    .into(),
            );
        }
        let data_parallel = match self.data_parallel {
            None => None,
            Some(_) if self.bf16 || self.infer || self.fusion || self.model == Model::Cnn => {
                return Err(
                    "--data-parallel trains the MLP or the transformer in F32 for now: no --bf16, \
                     --infer, --fusion or --model cnn"
                        .into(),
                )
            }
            Some(cards) => match topology {
                Topology::Single { tile, .. } => Some(DataParallel {
                    cards,
                    tiles: tile,
                    link: if self.ethernet {
                        Link::Ethernet
                    } else {
                        Link::Host
                    },
                }),
                Topology::Cards { .. } | Topology::TensorParallel { .. } => {
                    return Err("--data-parallel names its cards: no --cards".into())
                }
            },
        };
        // Traced unless asked not to, where traced training exists: one card a replica, no fusion.
        // It is the fastest way on every tile.
        let one_card = matches!(topology, Topology::Single { .. });
        let training = match self.train_trace.unwrap_or(one_card && !self.fusion) {
            false => Training::Eager,
            true if self.resident => Training::Traced(Batches::Resident),
            true => Training::Traced(Batches::Written),
        };
        if self.resident
            && (self.model == Model::Transformer || self.infer || training == Training::Eager)
        {
            return Err(
                "--resident-data is for traced MNIST training (one card or --data-parallel): no \
                 --model transformer, --infer or --eager"
                    .into(),
            );
        }
        if self.ethernet && cards != Some(2) {
            return Err("--ethernet joins the two cards --data-parallel names (e.g. 0,1)".into());
        }
        Ok(Args {
            model: self.model,
            topology,
            data_parallel,
            infer: self.infer.then_some(Inference {
                traced: self.trace,
                batch: self.batch,
                passes: self.passes,
            }),
            training,
            epochs: self.epochs,
            steps: self.steps,
            host: self.host,
            fusion: self.fusion,
            dtype: if self.bf16 { DType::BF16 } else { DType::F32 },
            hidden: self.hidden,
            activation: self.activation,
            update: if self.adam { Update::Adam } else { Update::Sgd },
        })
    }
}

/// `--hidden`'s layer sizes.
fn hidden(list: &str) -> Result<Vec<usize>, String> {
    let size = |s: &str| {
        s.trim()
            .parse()
            .map_err(|_| format!("--hidden {s}: not a number\n\n{USAGE}"))
    };
    list.split(',').map(size).collect()
}

/// `--data-parallel`'s cards.
fn distinct_cards(list: &str) -> Result<Vec<u16>, String> {
    let cards = list
        .split(',')
        .map(|c| c.trim().parse())
        .collect::<Result<Vec<u16>, _>>()
        .map_err(|_| format!("--data-parallel {list}: expected card numbers, e.g. 0,1"))?;
    if cards.len() < 2 || (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
        return Err(format!(
            "--data-parallel {list}: at least two distinct cards"
        ));
    }
    Ok(cards)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(line: &str) -> Result<Args, String> {
        parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn a_run_is_traced_where_it_can_be_unless_told_otherwise() {
        let written = Training::Traced(Batches::Written);
        for (line, training) in [
            ("", written),
            ("--eager", Training::Eager),
            ("--fusion", Training::Eager),
            ("--fusion --train-trace", written),
            ("--cards 0,1", Training::Eager),
            ("--data-parallel 0,1", written),
            ("--eager --train-trace", written),
            ("--resident-data", Training::Traced(Batches::Resident)),
        ] {
            assert_eq!(of(line).map(|a| a.training), Ok(training), "{line}");
        }
    }

    #[test]
    fn the_defaults_are_one_epoch_of_the_mlp_on_card_0() {
        let a = of("").unwrap();
        assert_eq!((a.model, a.epochs, a.steps), (Model::Mlp, 1, None));
        assert_eq!((a.topology, a.dtype), (Topology::single(0), DType::F32));
        assert_eq!((a.hidden, a.activation), (vec![512, 256], Act::Relu));
        assert_eq!((a.data_parallel, a.infer), (None, None));
        assert_eq!(a.update, Update::Sgd);
        assert_eq!(of("--adam").unwrap().update, Update::Adam);
    }

    #[test]
    fn tiles_apply_whichever_side_of_the_card_they_are_on() {
        let one = Topology::Single {
            card: 1,
            tile: TileChoice::Count(4),
        };
        for line in ["--tiles 4 --card 1", "--card 1 --tiles 4"] {
            assert_eq!(of(line).unwrap().topology, one, "{line}");
        }
        let replicas = of("--data-parallel 1,0 --ethernet --tiles 4").unwrap();
        let want = DataParallel {
            cards: vec![1, 0],
            tiles: TileChoice::Count(4),
            link: Link::Ethernet,
        };
        assert_eq!(replicas.data_parallel, Some(want));
    }

    #[test]
    fn what_does_not_go_together_is_refused() {
        for (line, why) in [
            ("--batch 0", "--batch must be"),
            ("--infer --batch 10001", "--batch must be"),
            ("--passes 0", "--passes at least 1"),
            ("--bf16 --model transformer", "--bf16 currently"),
            ("--bf16 --cards 0,1", "--bf16 currently"),
            ("--cards 0,1 --tiles 4", "several cards"),
            ("--data-parallel 0", "at least two distinct"),
            ("--data-parallel 1,1", "at least two distinct"),
            ("--data-parallel 0,x", "expected card numbers"),
            ("--data-parallel 0,1 --fusion", "in F32 for now"),
            ("--data-parallel 0,1 --cards 0,1", "names its cards"),
            ("--data-parallel 0,1,2 --ethernet", "joins the two cards"),
            ("--ethernet", "joins the two cards"),
            ("--resident-data --eager", "--resident-data is for"),
            ("--resident-data --infer", "--resident-data is for"),
            ("--adam --infer", "--adam trains MNIST"),
            ("--adam --data-parallel 0,1", "--adam trains MNIST"),
            ("--adam --model transformer", "--adam trains MNIST"),
            ("--hidden 5,", "--hidden : not a number"),
            ("--activation step", "not one of the choices"),
            ("--model gpt", "not mnist, cnn"),
            ("--steps", "--steps needs a value"),
            ("--steps many", "--steps many: not a number"),
            ("--card 70000", "--card 70000: not a number"),
            ("--verbose", "unknown argument --verbose"),
            ("--help", "usage: tt-mnist"),
        ] {
            let refused = of(line).unwrap_err();
            assert!(refused.contains(why), "{line}: {refused}");
        }
    }
}
