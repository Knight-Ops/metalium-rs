//! [`op::LOOP`]: what a block expands to, and what is refused.

use crate::dm::words::Loop;

#[test]
fn loop_record_validates_expands_and_refuses_malformed() {
    use super::*;
    let at = crate::l1::LISTED.base as u32 + 0x100;
    let header = Loop {
        reps: 3,
        body: 1,
        deltas: 1,
        gen_step: 1,
    }
    .encode();
    let deltas = [
        loop_delta_pos(0, 1),
        64,
        loop_delta_pos(0, 2),
        (-16i32) as u32,
        0,
        0,
        0,
        0,
    ];
    let body = [op::COPY_WORDS, at, at + 4096, 4, 4, 4, 0, 0];
    let block = [header, deltas, body];
    let mut seen = [(0u32, 0u32, 0u32); 3];
    let mut idx = 0usize;
    let checked = LoopBlock::decode(&block).unwrap();
    assert_eq!(checked.span(), 3);
    checked
        .each(|rep, body| {
            seen[idx] = (body[0][1], body[0][2], rep * checked.gen_step);
            idx += 1;
            Ok::<_, MoverError>(())
        })
        .unwrap();
    assert_eq!(idx, 3);
    assert_eq!(
        seen,
        [
            (at, at + 4096, 0),
            (at + 64, at + 4096 - 16, 1),
            (at + 128, at + 4096 - 32, 2),
        ]
    );
    assert_eq!(entry_span(header), 3);
    assert!(Mover::B.permits(op::LOOP));
    assert!(!Mover::NC.permits(op::LOOP));
    assert!(Entry::decode(ALL, header).is_err());

    // Refusals: reps 0/1/>MAX_EXTENT, nonzero reserved header word, word 0 delta,
    // entry_idx >= body_len, forbidden body op, truncated body.
    for bad_reps in [0, 1, record::MAX_EXTENT + 1] {
        let mut b = block;
        b[0][1] = bad_reps;
        assert_eq!(LoopBlock::decode(&b), Err(MoverError::RANGE));
    }
    let mut bad_res = block;
    bad_res[0][5] = 1;
    assert_eq!(LoopBlock::decode(&bad_res), Err(MoverError::OP));
    let mut bad_w0 = block;
    bad_w0[1][0] = loop_delta_pos(0, 0);
    assert_eq!(LoopBlock::decode(&bad_w0), Err(MoverError::RANGE));
    let mut bad_idx = block;
    bad_idx[1][0] = loop_delta_pos(1, 1);
    assert_eq!(LoopBlock::decode(&bad_idx), Err(MoverError::RANGE));
    for forbidden in [
        op::LOOP,
        op::CALL,
        op::PAIR_CALL,
        op::PAIR,
        op::BARRIER,
        op::SKIP_IF,
    ] {
        let b = [
            Loop {
                reps: 2,
                body: 1,
                deltas: 0,
                gen_step: 0,
            }
            .encode(),
            [forbidden, 0, 0, 0, 0, 0, 0, 0],
        ];
        assert_eq!(LoopBlock::decode(&b), Err(MoverError::OP));
    }
    let nc_write = [
        Loop {
            reps: 2,
            body: 1,
            deltas: 0,
            gen_step: 0,
        }
        .encode(),
        [op::WRITE, 0, 0, 0, 0, 0, 0, 0],
    ];
    assert_eq!(LoopBlock::decode(&nc_write), Err(MoverError::DIRECTION));
    assert_eq!(LoopBlock::decode(&block[..2]), Err(MoverError::LENGTH));
    let trunc_rec = [
        Loop {
            reps: 2,
            body: 1,
            deltas: 0,
            gen_step: 0,
        }
        .encode(),
        [record::GATHER, 0, 0, 0, 0, 0, 0, 0],
    ];
    assert_eq!(LoopBlock::decode(&trunc_rec), Err(MoverError::LENGTH));
}

/// A header's length is a word of the list: one that no list holds is a malformed header, not a
/// span that wraps.
#[test]
fn a_loop_too_long_for_a_list_has_no_span() {
    use super::*;
    for body in [TRACE_CHUNK_ENTRIES, u32::MAX - 1, u32::MAX] {
        assert_eq!(
            loop_span(
                Loop {
                    reps: 2,
                    body,
                    deltas: 0,
                    gen_step: 0
                }
                .encode()
            ),
            None,
            "{body}"
        );
        assert_eq!(
            entry_span(
                Loop {
                    reps: 2,
                    body,
                    deltas: 1,
                    gen_step: 0
                }
                .encode()
            ),
            1,
            "{body}"
        );
    }
    assert_eq!(
        loop_span(
            Loop {
                reps: 2,
                body: TRACE_CHUNK_ENTRIES - 1,
                deltas: 0,
                gen_step: 0
            }
            .encode()
        ),
        Some(TRACE_CHUNK_ENTRIES as usize)
    );
}
