//! MNIST as the binary carries it, and what a step takes of it: a batch's labels, or a batch
//! selected on the card from the training set kept there (`--resident-data`).

use burn::backend::Autodiff;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::resident::ResidentSet;
use burn_tt::{InputPayload, TtBackend, TtDevice, TtTensor};
use tt_mnist::trace::{primitive_float, primitive_int};

use crate::cli::Batches;
use crate::{BATCH, PIXELS};

type Ad = Autodiff<TtBackend>;

pub(super) struct Split {
    pub(super) images: Vec<f32>,
    pub(super) labels: Vec<u8>,
    pub(super) n: usize,
}

fn inflate(packed: &[u8]) -> Vec<u8> {
    miniz_oxide::inflate::decompress_to_vec(packed).expect("the embedded data inflates")
}

fn idx(images: &[u8], labels: &[u8]) -> Split {
    let word = |b: &[u8], i: usize| {
        let word = b[4 * i..]
            .first_chunk()
            .expect("an IDX file has its header");
        u32::from_be_bytes(*word)
    };
    assert_eq!(word(images, 0), 0x803, "not an IDX image file");
    assert_eq!(word(labels, 0), 0x801, "not an IDX label file");
    let n = word(images, 1) as usize;
    assert_eq!(n, word(labels, 1) as usize);
    Split {
        images: images[16..].iter().map(|&p| f32::from(p) / 255.0).collect(),
        labels: labels[8..].to_vec(),
        n,
    }
}

pub(super) fn mnist() -> (Split, Split) {
    macro_rules! embedded {
        ($name:literal) => {
            inflate(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/",
                $name,
                ".deflate"
            )))
        };
    }
    (
        idx(
            &embedded!("train-images-idx3-ubyte"),
            &embedded!("train-labels-idx1-ubyte"),
        ),
        idx(
            &embedded!("t10k-images-idx3-ubyte"),
            &embedded!("t10k-labels-idx1-ubyte"),
        ),
    )
}

pub(super) fn labels<B: Backend>(
    split: &Split,
    from: usize,
    n: usize,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    let y: Vec<i32> = split.labels[from..from + n]
        .iter()
        .map(|&l| i32::from(l))
        .collect();
    Tensor::from_data(TensorData::new(y, [n]), device)
}

/// What `--resident-data` may hold on a card: the training set (~200 MB as stored) with room.
const RESIDENT_BUDGET: u64 = 512 << 20;

/// Where a traced step's batches come from: what its trace is captured on, and what a replay
/// writes for another batch.
pub(super) enum Feed {
    /// The batch itself, written to the card each step.
    Written,
    /// The training set on the card (`burn_tt::resident`), of which a step names its rows.
    Resident(ResidentSet),
}

impl Feed {
    /// A resident set holds the first `samples` training images and their labels, on `device`.
    pub(super) fn new(
        batches: Batches,
        train: &Split,
        samples: usize,
        device: &TtDevice,
    ) -> Result<Self, String> {
        if batches == Batches::Written {
            return Ok(Self::Written);
        }
        let images = train.images[..samples * PIXELS].to_vec();
        let labels: Vec<i32> = train.labels[..samples]
            .iter()
            .map(|&l| i32::from(l))
            .collect();
        let columns = vec![
            TensorData::new(images, [samples, PIXELS]),
            TensorData::new(labels, [samples]),
        ];
        let set = ResidentSet::upload(device, columns, RESIDENT_BUDGET);
        set.map(Self::Resident)
            .map_err(|e| format!("--resident-data: {e}"))
    }

    /// The tensors a trace is captured on, holding the batch from training image `at` on.
    pub(super) fn inputs(
        &self,
        train: &Split,
        at: usize,
        device: &TtDevice,
    ) -> Result<Vec<TtTensor>, String> {
        match self {
            Self::Written => {
                let x = train.images[at * PIXELS..(at + BATCH) * PIXELS].to_vec();
                let x = Tensor::<Ad, 2>::from_data(TensorData::new(x, [BATCH, PIXELS]), device);
                let y = labels::<Ad>(train, at, BATCH, device);
                Ok(vec![primitive_float(x), primitive_int(y)])
            }
            Self::Resident(set) => {
                let rows = set.indices(&rows_from(at));
                let rows = rows.map_err(|e| format!("--resident-data: {e}"))?;
                Ok(vec![rows.into_primitive()])
            }
        }
    }

    /// The images and labels `inputs` stand for, as a step takes them: selected on the card where
    /// they are rows of the resident set.
    pub(super) fn batch(&self, inputs: &[TtTensor]) -> (Tensor<Ad, 2>, Tensor<Ad, 1, Int>) {
        let int = |t: &TtTensor| Tensor::<TtBackend, 1, Int>::from_primitive(t.clone());
        match self {
            Self::Written => {
                let x = Tensor::from_primitive(TensorPrimitive::Float(inputs[0].clone()));
                (Tensor::from_inner(x), Tensor::from_inner(int(&inputs[1])))
            }
            Self::Resident(set) => {
                let rows = int(&inputs[0]);
                let n = rows.dims()[0];
                let mut columns = set.batch(&rows).into_iter();
                let x = columns.next().and_then(burn_tt::resident::Column::float);
                let y = columns.next().and_then(burn_tt::resident::Column::int);
                let x = x.expect("the set's first column is the images");
                let y = y.expect("the set's second column is the labels");
                (Tensor::from_inner(x), Tensor::from_inner(y.reshape([n])))
            }
        }
    }

    /// What a replay writes into the inputs for the batch from training image `at` on.
    pub(super) fn payloads(&self, train: &Split, at: usize) -> Vec<InputPayload> {
        match self {
            Self::Written => {
                let labels = &train.labels[at..at + BATCH];
                vec![
                    InputPayload::F32(train.images[at * PIXELS..(at + BATCH) * PIXELS].to_vec()),
                    InputPayload::Bits(labels.iter().map(|&l| u32::from(l)).collect()),
                ]
            }
            Self::Resident(_) => vec![InputPayload::Bits(rows_from(at))],
        }
    }
}

/// Rows `[at, at + BATCH)`: a batch's indices into the resident set.
fn rows_from(at: usize) -> Vec<u32> {
    (at..at + BATCH).map(|r| r as u32).collect()
}
