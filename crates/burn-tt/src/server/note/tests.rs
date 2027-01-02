//! What a note writes down, what it refuses, and what a capture held to it finds.

use std::sync::Arc;

use burn_backend::TensorData;
use tt_kernels::kind::{ADD_SCALAR, MUL_SCALAR};
use tt_kernels::sfpu::SfpuOp;

use super::*;
use crate::server;

/// Nothing is attached here: an op that left the note would fail.
const DEVICE: TtDevice = TtDevice::new(u16::MAX - 21);

const DIMS: [usize; 2] = [32, 32];

const ANSWERS: Answers = Answers {
    math: tt_kernels::sfpu::approx::MathMode::Precise,
    batched_layout: false,
    linked_units: 0,
    reads_numbers: true,
};

fn scalar(kind: SfpuOp, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

/// `step` noted on an input and a state's tensor, whose buffers are others in each call: it returns what it
/// leaves.
fn noted_by(
    answers: Answers,
    step: impl FnOnce(BufferName, BufferName) -> BufferName,
) -> Result<Noted, TtError> {
    let (input, state) = (name(DIMS), name(DIMS));
    let known = [(input, Token::Input(0)), (state, Token::State(0))];
    let open = note(DEVICE, known, answers, [].into())?;
    let left = step(input, state);
    open.left([left]);
    open.noted()
}

fn noted(step: impl FnOnce(BufferName, BufferName) -> BufferName) -> Noted {
    noted_by(ANSWERS, step).unwrap()
}

fn times(a: BufferName, number: f32) -> BufferName {
    server::eltwise_op(DEVICE, scalar(MUL_SCALAR, number), a, None, None).0
}

fn sum(a: BufferName, b: BufferName) -> BufferName {
    let add = scalar(tt_kernels::kind::ADD, 0.0);
    server::eltwise_op(DEVICE, add, a, Some(b), None).0
}

fn from_values(values: &[f32]) -> BufferName {
    let data = TensorData::new(values.to_vec(), [1, values.len()]);
    server::upload(DEVICE, Arc::new(data), 1, values.len())
}

#[test]
fn a_step_is_the_same_whatever_its_buffers_and_numbers() {
    let step = |number| noted(|x, s| sum(times(x, number), s));
    let (a, b) = (step(0.5), step(f32::NAN));
    assert_eq!(a.differs(&b), None);
    assert_eq!(a.len(), 2);
    let number = |bits| vec![NotedNumber { op: 0, bits }];
    assert_eq!(a.numbers, number(0.5f32.to_bits()));
    assert_eq!(b.numbers, number(f32::NAN.to_bits()));
    assert_eq!(a.left, [Token::Result(1)]);
}

#[test]
fn another_op_operand_or_result_is_another_step() {
    let step = noted(|x, s| sum(times(x, 0.5), s));
    let differs = |other: &dyn Fn(BufferName, BufferName) -> BufferName, how: &str| {
        let said = step.differs(&noted(other)).unwrap_or_default();
        assert!(
            said.contains(how),
            "{said}\n  where this was expected: {how}"
        );
    };
    differs(
        &|x, s| {
            let more = server::eltwise_op(DEVICE, scalar(ADD_SCALAR, 0.5), x, None, None);
            sum(more.0, s)
        },
        "op 0 was",
    );
    differs(&|x, s| sum(times(s, 0.5), x), "a number, state 0,");
    differs(&|x, _| sum(times(x, 0.5), name(DIMS)), "outside buffer");
    differs(&|x, _| times(x, 0.5), "and is nothing");
    differs(
        &|x, s| {
            let first = times(x, 0.5);
            sum(first, s);
            first
        },
        "tensor 0 of what the step leaves was result 1, and is result 0",
    );
}

/// Without ops that read their number, each number is a parameter as the rest are.
#[test]
fn a_number_no_op_can_read_is_part_of_the_step() {
    let answers = Answers {
        reads_numbers: false,
        ..ANSWERS
    };
    let step = |number| noted_by(answers, |x, _| times(x, number)).unwrap();
    assert!(step(0.5).numbers.is_empty());
    assert_eq!(step(0.5).differs(&step(0.5)), None);
    assert!(step(0.0).differs(&step(-0.0)).is_some());
}

#[test]
fn values_from_the_host_are_part_of_the_step() {
    let step = |values: &[f32]| noted(|x, _| sum(x, from_values(values)));
    let one = step(&[1.0, 2.0]);
    assert_eq!(one.differs(&step(&[1.0, 2.0])), None);
    let said = one.differs(&step(&[1.0, 3.0])).unwrap();
    assert!(said.contains("one of the step's inputs"), "{said}");
}

#[test]
fn what_a_replay_cannot_do_is_refused_by_name() {
    let refused = |why: &str, step: &dyn Fn(BufferName)| {
        let said = noted_by(ANSWERS, |x, _| {
            step(x);
            // A step goes on after what is refused: the first reason is given.
            server::random(DEVICE, DIMS, crate::random::Draw::Unit, 0).0
        });
        let said = said.unwrap_err().to_string();
        assert!(
            said.contains(why),
            "{said}\n  where this was expected: {why}"
        );
    };
    refused("random numbers", &|_| ());
    refused("on the host, which a replay does not", &|x| {
        let read = server::try_download(DEVICE, x, DIMS[0], DIMS[1]).unwrap();
        assert_eq!(read, vec![0.0; DIMS[0] * DIMS[1]]);
    });
    refused("an op on", &|x| {
        let other = TtDevice::new(u16::MAX - 22);
        server::eltwise_op(other, scalar(MUL_SCALAR, 2.0), x, None, None);
    });
    assert!(!noting());
}

#[test]
fn one_step_is_watched_at_a_time() {
    let open = note(DEVICE, [], ANSWERS, [].into()).unwrap();
    assert!(note(DEVICE, [], ANSWERS, [].into()).is_err());
    assert!(noting());
    aside(|| assert!(!noting()));
    assert!(noting());
    drop(open);
    assert!(!noting());
}

const NUMBERS: BufferName = BufferName::of_number(99);

/// The slot each op was given, if it was.
type Slots = Vec<Option<(BufferName, usize)>>;

/// The capture of a step of two numbers and a tensor from the host, held to `noted`: the slots its ops were given,
/// and what the capture was found to be.
fn followed(
    noted: &Arc<Noted>,
    numbers: [f32; 2],
    dims: [usize; 2],
    host: &[f32],
) -> (Slots, Result<(), TtError>) {
    let open = follow(
        DEVICE,
        noted.clone(),
        [].into(),
        vec![None, Some(0)],
        Some(NUMBERS),
    )
    .unwrap();
    from_host(DEVICE, bytemuck::cast_slice(host));
    sent(DEVICE, "upload", &[[1, host.len()]]);
    let slots = numbers.map(|number| {
        let slot = slot(&scalar(MUL_SCALAR, number), true);
        sent(DEVICE, "eltwise", &[dims]);
        slot
    });
    // Another device's op is not the capture's.
    sent(TtDevice::new(u16::MAX - 22), "eltwise", &[dims]);
    (slots.to_vec(), open.followed())
}

#[test]
fn a_capture_is_held_to_its_note() {
    let step = noted(|x, _| {
        from_values(&[1.0, 2.0]);
        times(times(x, 3.0), 4.0)
    });
    let step = Arc::new(step);
    let (slots, same) = followed(&step, [3.0, 4.0], DIMS, &[1.0, 2.0]);
    same.unwrap();
    assert_eq!(slots, [None, Some((NUMBERS, 0))]);

    let differs = |(_, found): (Slots, Result<(), TtError>), how: &str| {
        let said = found.unwrap_err().to_string();
        assert!(
            said.contains(how),
            "{said}\n  where this was expected: {how}"
        );
    };
    differs(
        followed(&step, [3.0, 5.0], DIMS, &[1.0, 2.0]),
        "number 1 is",
    );
    differs(
        followed(&step, [3.5, 4.0], DIMS, &[1.0, 2.0]),
        "number 0 is",
    );
    differs(followed(&step, [3.0, 4.0], [32, 64], &[1.0, 2.0]), "op 1");
    differs(
        followed(&step, [3.0, 4.0], DIMS, &[1.0, 2.5]),
        "other values",
    );
    let open = follow(DEVICE, step, [].into(), vec![None, Some(0)], Some(NUMBERS)).unwrap();
    differs((Vec::new(), open.followed()), "0 ops of the 3 noted");
}

#[test]
fn a_token_is_itself_in_a_note_s_text() {
    for token in [
        Token::Input(3),
        Token::State(0),
        Token::Result(12),
        Token::Outside(BufferName::of_number(7)),
    ] {
        assert_eq!(Token::unpacked(token.packed()), Some(token));
        assert_eq!(
            spelled(&format!("({}, [32, 7])", token.packed())),
            format!("({token}, [32, 7])")
        );
    }
}
