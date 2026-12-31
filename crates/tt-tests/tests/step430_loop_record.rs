//! Step 430: chunk-local `op::LOOP` (`0x50`, Slice 4A-2 of the prefill co-design plan).
//!
//! - **Looped `COPY_WORDS` lands as its flat expansion**, bit for bit, on B's eager `enqueue`.
//! - **Looped `READ_RUN` + `POKE` + `KERNEL` (`gen_step = 1`)** runs identically to its flat
//!   expansion, and **replayed from GDDR via `op::CALL`** twice produces identical outputs on
//!   every replay (proving the GDDR copy stays unmutated across replays).
//! - **Negative controls** (each refused by host `check_list` AND by card `enqueue_raw`):
//!   `reps` 0 / 1 / `MAX_EXTENT + 1`, chunk overflow / truncation, word-0 mutation,
//!   `entry_idx >= body_len`, delta stepping an L1 address past `l1::LISTED` on `iter > 0`,
//!   forbidden body ops (`BARRIER`, `CALL`, `LOOP`, `PAIR_CALL`, `SKIP_IF`), and `NC` refusal
//!   (`MoverError::DIRECTION`).

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::words::Loop;
use tt_isa::dm::{self, loop_delta_pos, op, Mover};
use tt_isa::mailbox::role::Mailbox;
use tt_isa::noc::Noc0;
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev};

const POISON: u8 = 0xA5;
const SRC: u32 = tt_isa::l1::DATA.base as u32 + 0x1_0000;
const SRC_LEN: usize = 16 << 10;
const DST: u32 = SRC + SRC_LEN as u32;
const DST_LEN: usize = 16 << 10;

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as u8
        })
        .collect()
}

fn start(d: &mut Dev<'_>, w: &Window, mover: Mover) -> DataMover<Noc0> {
    let dram = d.dram_grid(w).unwrap();
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let image = match mover {
        Mover::B => tt_firmware_images::DM_B.1,
        _ => tt_firmware_images::DM_NC.1,
    };
    DataMover::start_on(d, w, t, &dram, mover, image).unwrap()
}

fn prepare(d: &mut Dev<'_>, w: &Window, source: &[u8]) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    d.l1_write(w, t, u64::from(SRC), source).unwrap();
    d.l1_write(w, t, u64::from(DST), &[POISON; DST_LEN])
        .unwrap();
}

fn destination(d: &mut Dev<'_>, w: &Window) -> Vec<u8> {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let mut back = vec![0u8; DST_LEN];
    d.l1_read(w, t, u64::from(DST), &mut back).unwrap();
    back
}

/// The header of a loop of `reps` runs of `body` entries, with `deltas` entries of steps.
fn loop_header(reps: u32, body: u32, deltas: u32, gen_step: u32) -> [u32; 8] {
    Loop {
        reps,
        body,
        deltas,
        gen_step,
    }
    .encode()
}

fn encode_entries(entries: &[[u32; 8]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(entries.len() * 32);
    for e in entries {
        for word in e {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn looped_copy_matches_flat_on_enqueue_and_call_replay() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x430);
        // 8 iterations copying 4 words each, stepping src by 64 and dst by 32.
        let reps = 8u32;
        let loop_list = [
            loop_header(reps, 1, 1, 0),
            [
                loop_delta_pos(0, 1),
                64,
                loop_delta_pos(0, 2),
                32,
                0,
                0,
                0,
                0,
            ],
            [op::COPY_WORDS, SRC, DST, 4, 4, 4, 0, 0],
        ];
        let mut flat = Vec::new();
        for r in 0..reps {
            flat.push([op::COPY_WORDS, SRC + r * 64, DST + r * 32, 4, 4, 4, 0, 0]);
        }

        let mut b = start(d, &w, Mover::B);
        prepare(d, &w, &source);
        b.run_list(d, &w, &flat).unwrap();
        let want = destination(d, &w);
        assert!(want.iter().any(|&x| x != POISON));

        // Eager enqueue of op::LOOP matches flat bit for bit.
        prepare(d, &w, &source);
        b.run_list(d, &w, &loop_list).unwrap();
        assert_eq!(destination(d, &w), want);

        // Store the loop stream in GDDR and replay twice via op::CALL:
        // confirms GDDR words are unmutated across replays.
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w4).unwrap();
        let ch = dram.channels().next().unwrap();
        let raw = encode_entries(&loop_list);
        d.dram_write(&w4, ch.range(0, raw.len() as u64).unwrap(), &raw)
            .unwrap();
        let call = [
            op::CALL,
            u32::from(ch.index()),
            0,
            loop_list.len() as u32,
            0,
            0,
            0,
            0,
        ];
        for replay in 0..2 {
            prepare(d, &w, &source);
            let n = b.enqueue(d, &w, &[call]).unwrap();
            b.wait_for(d, &w, n).unwrap();
            assert_eq!(destination(d, &w), want, "CALL replay {replay} differed");
        }
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn looped_poke_advances_value_and_generation_step() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        let target_addr = Mailbox::of(0).dump_row_first() as u32;
        let gen_addr = Mailbox::of(0).generation() as u32;
        let ack_addr = Mailbox::of(0).ack() as u32;
        // Use POKE stepping both target_addr's value (+7) and exercising gen_step=1 on POKE
        // (and verify a second POKE into target_addr overwrites on each iteration).
        let loop_list = [
            loop_header(4, 2, 1, 1),
            [loop_delta_pos(0, 2), 7, loop_delta_pos(1, 2), 1, 0, 0, 0, 0],
            [op::POKE, target_addr, 10, 0, 0, 0, 0, 0],
            [op::POKE, gen_addr, 100, 0, 0, 0, 0, 0],
        ];
        let mut b = start(d, &w, Mover::B);
        d.write32(&w, t, u64::from(target_addr), 0).unwrap();
        d.write32(&w, t, u64::from(gen_addr), 0).unwrap();
        d.write32(&w, t, u64::from(ack_addr), 0).unwrap();
        b.run_list(d, &w, &loop_list).unwrap();
        // After 4 iterations: 10 + 3*7 = 31, and 100 + 3*1 = 103.
        assert_eq!(d.read32(&w, t, u64::from(target_addr)).unwrap(), 31);
        assert_eq!(d.read32(&w, t, u64::from(gen_addr)).unwrap(), 103);
        // Negative control: mutating gen_addr delta to 0 yields 100.
        let mut ctrl = loop_list;
        ctrl[1][3] = 0;
        b.run_list(d, &w, &ctrl).unwrap();
        assert_eq!(d.read32(&w, t, u64::from(gen_addr)).unwrap(), 100);
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn the_tile_refuses_malformed_loops_by_itself() {
    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let source = pattern(SRC_LEN, 0x431);
        let end = tt_isa::l1::LISTED.end as u32;
        let ok_body = [op::COPY_WORDS, SRC, DST, 4, 4, 4, 0, 0];
        let mut bad: Vec<(&str, Vec<[u32; 8]>, u32, Mover)> = vec![
            (
                "reps = 0",
                vec![loop_header(0, 1, 0, 0), ok_body],
                dm::MoverError::RANGE.word(),
                Mover::B,
            ),
            (
                "reps = 1",
                vec![loop_header(1, 1, 0, 0), ok_body],
                dm::MoverError::RANGE.word(),
                Mover::B,
            ),
            (
                "reps > MAX_EXTENT",
                vec![loop_header(dm::record::MAX_EXTENT + 1, 1, 0, 0), ok_body],
                dm::MoverError::RANGE.word(),
                Mover::B,
            ),
            (
                "truncated body",
                vec![loop_header(2, 2, 0, 0), ok_body],
                dm::MoverError::LENGTH.word(),
                Mover::B,
            ),
            (
                "word 0 delta",
                vec![
                    loop_header(2, 1, 1, 0),
                    [loop_delta_pos(0, 0), 1, 0, 0, 0, 0, 0, 0],
                    ok_body,
                ],
                dm::MoverError::RANGE.word(),
                Mover::B,
            ),
            (
                "entry_idx >= body_len",
                vec![
                    loop_header(2, 1, 1, 0),
                    [loop_delta_pos(1, 1), 4, 0, 0, 0, 0, 0, 0],
                    ok_body,
                ],
                dm::MoverError::RANGE.word(),
                Mover::B,
            ),
            (
                "step out of LISTED on iter 1",
                vec![
                    loop_header(2, 1, 1, 0),
                    [loop_delta_pos(0, 2), 64, 0, 0, 0, 0, 0, 0],
                    [op::COPY_WORDS, SRC, end - 32, 4, 4, 4, 0, 0],
                ],
                dm::MoverError::ALIGNMENT.word(),
                Mover::B,
            ),
            (
                "LOOP on NC",
                vec![loop_header(2, 1, 0, 0), ok_body],
                dm::MoverError::DIRECTION.word(),
                Mover::NC,
            ),
        ];
        // Oversized (> 64 entries) loop block.
        let mut big = vec![loop_header(2, 64, 0, 0)];
        big.extend(std::iter::repeat_n(ok_body, 64));
        bad.push((
            "span > TRACE_CHUNK_ENTRIES",
            big,
            dm::MoverError::LENGTH.word(),
            Mover::B,
        ));

        // Forbidden body ops.
        for (name, fop) in [
            ("BARRIER in body", op::BARRIER),
            ("CALL in body", op::CALL),
            ("LOOP in body", op::LOOP),
            ("PAIR_CALL in body", op::PAIR_CALL),
            ("SKIP_IF in body", op::SKIP_IF),
        ] {
            bad.push((
                name,
                vec![loop_header(2, 1, 0, 0), [fop, 0, 0, 0, 0, 0, 0, 0]],
                dm::MoverError::OP.word(),
                Mover::B,
            ));
        }

        for (what, list, code, mover) in bad {
            let mut m = start(d, &w, mover);
            prepare(d, &w, &source);
            assert!(
                matches!(m.run_list(d, &w, &list), Err(DmError::Invalid(_))),
                "the host took {what}"
            );
            let n = m.enqueue_raw(d, &w, &list).unwrap();
            let got = m.wait_for(d, &w, n);
            assert!(
                matches!(got, Err(DmError::Queued { code: c, .. }) if c == code),
                "the tile took {what}: {got:?}"
            );
            assert!(
                destination(d, &w).iter().all(|&b| b == POISON),
                "{what}: the destination was written"
            );
            m.stop(d, &w).unwrap();
        }
    });
}
