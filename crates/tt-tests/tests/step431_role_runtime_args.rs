//! Step 431: role runtime arguments (`tt_isa::mailbox::ARG[0..4]`, `mailbox::params::PARAMED`,
//! Slice 4B of the prefill co-design plan).
//!
//! - **`ReplaceLo16` (hi + lo)** patches two `SFPLOADI` immediates on the fly from one cached
//!   program binary in `PROGRAM_CACHE`: poking two different FP32 scalars into `ARG[0]` runs
//!   from the **exact same cache address** and produces bit-exact results for both scalars.
//! - **`ReplaceWord`** replaces an entire instruction word from `ARG[1]` (`SFPNOP` vs `SFPADD`).
//! - **`LoopCount` (`PARAMED | LOOPED`)** runs a cached loop with `ARG[0] = 2` then `ARG[0] = 5`
//!   repetitions from one binary.
//! - **Negative controls** (refused by role panic / `MoverError::ROLE` or encoding checks):
//!   `param_count == 0`, `param_count > params::MAX`, invalid `kind`, `word_idx >= code_len`,
//!   `loop_idx >= n_loops`, `LoopCount` value `0` or `> params::LOOP_COUNT_MAX`, and
//!   `PARAMED | FUSED`.

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::{self, op};
use tt_isa::mailbox::params::{self, Kind};
use tt_isa::mailbox::role::Mailbox;
use tt_isa::mailbox::{self, loops, Descriptor};
use tt_isa::sfpu::{self, loadi_mode, store_format};
use tt_kernels::code::{Code, Loop};
use tt_kernels::dm::{DataMover, DmError};
use tt_tests::backend::GATE_TILE;
use tt_tests::harness::{in_device, tile, Dev, DST_FMT_FP32};

const CACHE_AT: u64 = tt_isa::l1::PROGRAM_CACHE.base;
const DUMP_ROWS: u32 = 4;

fn push_window() -> u32 {
    if cfg!(feature = "silicon") {
        0
    } else {
        mailbox::SIM_PUSH_WINDOW
    }
}

fn load_roles(d: &mut Dev<'_>, w: &Window) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    for thread in 0..3u32 {
        let mb = Mailbox::of(thread);
        d.write32(w, t, mb.status(), 0).unwrap();
        d.write32(w, t, mb.generation(), 0).unwrap();
        d.write32(w, t, mb.ack(), 0).unwrap();
        let desc = Descriptor {
            thread_index: thread,
            dst_access_fmt: DST_FMT_FP32,
            program_len: 0,
            dump_row_first: 0,
            dump_row_count: 0,
            trace: 0,
            push_window: push_window(),
            program_addr: 0,
            unwedge: 0,
            mop_cfg: None,
        };
        for (a, v) in desc.writes(mb) {
            d.write32(w, t, a, v).unwrap();
        }
        // Generation 1 puts the runner in resident mode and acknowledges once idle.
        d.write32(w, t, mb.generation(), 1).unwrap();
    }
    d.load_and_start_together(w, t, &tt_firmware_images::ROLES)
        .unwrap();
    for thread in 0..3u32 {
        let mb = Mailbox::of(thread);
        d.wait_for_mailbox(
            w,
            t,
            mb.ack(),
            mb.panic_code(),
            tt_tests::harness::BUDGET,
            |v| v == 1,
        )
        .unwrap()
        .unwrap_or_else(|e| panic!("role {thread} failed to enter resident mode: {e}"));
    }
}

fn write_words(d: &mut Dev<'_>, w: &Window, at: u64, words: &[u32]) {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    d.l1_write(w, t, at, &bytes).unwrap();
}

fn read_words(d: &mut Dev<'_>, w: &Window, at: u64, count: usize) -> Vec<u32> {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let mut back = vec![0u8; count * 4];
    d.l1_read(w, t, at, &mut back).unwrap();
    back.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn dump_words(d: &mut Dev<'_>, w: &Window, mb: Mailbox, rows: u32) -> Vec<u32> {
    let t = tile(d, GATE_TILE.0, GATE_TILE.1);
    let mut out = Vec::with_capacity((rows * mailbox::DUMP_ROW_WORDS) as usize);
    for r in 0..rows {
        for c in 0..mailbox::DUMP_ROW_WORDS {
            out.push(d.read32(w, t, mb.dump_offset(r, c)).unwrap());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_t1_paramed(
    d: &mut Dev<'_>,
    w: &Window,
    b: &mut DataMover<tt_isa::noc::Noc0>,
    addr: u64,
    len_word: u32,
    args: [u32; 4],
    gen: u32,
    expect_ok: bool,
) -> Result<(), DmError> {
    let mb = Mailbox::of(1);
    let desc = Descriptor {
        thread_index: 1,
        dst_access_fmt: DST_FMT_FP32,
        program_len: len_word,
        dump_row_first: 0,
        dump_row_count: DUMP_ROWS,
        trace: 0,
        push_window: push_window(),
        program_addr: addr as u32,
        unwedge: 0,
        mop_cfg: None,
    };
    let mut list: Vec<[u32; 8]> = desc
        .writes(mb)
        .into_iter()
        .map(|(a, v)| [op::POKE, a as u32, v, 0, 0, 0, 0, 0])
        .collect();
    for (k, &v) in args.iter().enumerate() {
        list.push([op::POKE, mb.arg(k as u32) as u32, v, 0, 0, 0, 0, 0]);
    }
    list.push([op::KERNEL, gen, 0, 0, addr as u32, len_word, 0, 0]);
    let res = b.run_list(d, w, &list);
    if expect_ok {
        res.as_ref().expect("expected PARAMED run to succeed");
    }
    res
}

#[test]
fn paramed_loadi_and_replace_word_share_one_cached_binary() {
    // T1 SFPU program:
    //   0: SFPLOADI(l0, UPPER, hi)  <- ReplaceLo16(arg=0, shift16=true)
    //   1: SFPLOADI(l0, LOWER, lo)  <- ReplaceLo16(arg=0, shift16=false)
    //   2: SFPLOADI(l1, UPPER, 2.0 hi)
    //   3: SFPLOADI(l1, LOWER, 2.0 lo)
    //   4: SFPNOP                   <- ReplaceWord(arg=1): NOP or SFPADD(l0, l1, l0)
    //   5: SFPSTORE(l0, FP32, 0, 0)
    let base_bits = 1.0f32.to_bits();
    let two = sfpu::load_f32(1, 2.0f32.to_bits()).unwrap();
    let ins = vec![
        sfpu::loadi(0, loadi_mode::UPPER, base_bits >> 16).unwrap(),
        sfpu::loadi(0, loadi_mode::LOWER, base_bits & 0xffff).unwrap(),
        two[0],
        two[1],
        sfpu::nop(),
        sfpu::store(0, store_format::FP32, 0, 0).unwrap(),
    ];
    let code = Code::plain(ins);
    let raw = code.stored().unwrap();
    let (words, len_word) = Code::pack_params(
        &[
            (Kind::ReplaceLo16, 0, true, 0),
            (Kind::ReplaceLo16, 0, false, 1),
            (Kind::ReplaceWord, 1, false, 4),
        ],
        raw,
    )
    .unwrap();
    let nop_word = sfpu::nop().word();
    let add_word = sfpu::add(1, 0, 0).unwrap().word();

    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        d.release_tensix_backend(&w, t).unwrap();
        let mut b =
            DataMover::start_on(d, &w, t, &dram, dm::Mover::B, tt_firmware_images::DM_B.1).unwrap();
        load_roles(d, &w);
        write_words(d, &w, CACHE_AT, &words);

        let before = words.clone();
        let cases = [
            (3.25f32, nop_word, 3.25f32),
            (-17.5f32, nop_word, -17.5f32),
            (3.25f32, add_word, 5.25f32),
            (-17.5f32, add_word, -15.5f32),
        ];
        for (i, (val, op_word, want)) in cases.into_iter().enumerate() {
            run_t1_paramed(
                d,
                &w,
                &mut b,
                CACHE_AT,
                len_word,
                [val.to_bits(), op_word, 0, 0],
                (i as u32) + 2,
                true,
            )
            .unwrap();
            let dumped = dump_words(d, &w, Mailbox::of(1), 1);
            assert_eq!(
                dumped[0],
                want.to_bits(),
                "case {i}: val={val} op={op_word:#x} got={} want={want}",
                f32::from_bits(dumped[0])
            );
        }
        assert_eq!(
            read_words(d, &w, CACHE_AT, before.len()),
            before,
            "PROGRAM_CACHE must stay immutable"
        );
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn paramed_loop_count_runs_variable_iterations_from_one_binary() {
    // T1 SFPU program with a loop whose trip count comes from ARG[0]:
    //   0..2: l0 = 0.0
    //   2..4: l1 = 1.0
    //   4..6: loop { l0 = l0 + l1; nop }   (count overridden by ARG[0])
    //   6:    SFPSTORE(l0, FP32, 0, 0)
    let zero = sfpu::load_f32(0, 0.0f32.to_bits()).unwrap();
    let one = sfpu::load_f32(1, 1.0f32.to_bits()).unwrap();
    let ins = vec![
        zero[0],
        zero[1],
        one[0],
        one[1],
        sfpu::add(1, 0, 0).unwrap(),
        sfpu::nop(),
        sfpu::store(0, store_format::FP32, 0, 0).unwrap(),
    ];
    let code = Code {
        ins,
        loops: vec![Loop {
            start: 4,
            len: 2,
            count: 1,
        }],
    };
    let raw = code.stored().unwrap();
    let (words, len_word) = Code::pack_params(&[(Kind::LoopCount, 0, false, 0)], raw).unwrap();

    in_device(|d| {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let t = tile(d, GATE_TILE.0, GATE_TILE.1);
        d.release_tensix_backend(&w, t).unwrap();
        let mut b =
            DataMover::start_on(d, &w, t, &dram, dm::Mover::B, tt_firmware_images::DM_B.1).unwrap();
        load_roles(d, &w);
        write_words(d, &w, CACHE_AT, &words);

        let before = words.clone();
        for (i, count) in [2u32, 5u32].into_iter().enumerate() {
            run_t1_paramed(
                d,
                &w,
                &mut b,
                CACHE_AT,
                len_word,
                [count, 0, 0, 0],
                (i as u32) + 2,
                true,
            )
            .unwrap();
            let dumped = dump_words(d, &w, Mailbox::of(1), 1);
            assert_eq!(
                dumped[0],
                (count as f32).to_bits(),
                "LoopCount={count}: got {}",
                f32::from_bits(dumped[0])
            );
        }
        assert_eq!(
            read_words(d, &w, CACHE_AT, before.len()),
            before,
            "PROGRAM_CACHE must stay immutable"
        );
        b.stop(d, &w).unwrap();
    });
}

#[test]
fn paramed_header_encoding_and_negative_controls() {
    // Round-trip & invalid encodings in tt-isa.
    for (k, arg, sh, target) in [
        (Kind::ReplaceWord, 0, false, 0),
        (Kind::ReplaceWord, 3, false, 123),
        (Kind::ReplaceLo16, 1, true, 45),
        (Kind::ReplaceLo16, 2, false, 65535),
        (Kind::LoopCount, 0, false, 0),
    ] {
        let e = params::entry(k, arg, sh, target).unwrap();
        assert_eq!(params::decode(e), Some((k, arg, sh, target)));
    }
    assert_eq!(params::entry(Kind::ReplaceWord, 4, false, 0), None);
    assert_eq!(params::entry(Kind::ReplaceWord, 0, true, 0), None);
    assert_eq!(params::entry(Kind::LoopCount, 0, true, 0), None);
    assert_eq!(params::decode(3 << 28), None); // invalid kind
    assert_eq!(params::decode(1 << 31), None); // reserved bit

    // PARAMED | FUSED refused by dataflow::program.
    assert!(!tt_isa::dataflow::program(
        CACHE_AT as u32,
        10 | params::PARAMED | tt_isa::ttinsn::FUSED
    ));
    assert!(tt_isa::dataflow::program(
        CACHE_AT as u32,
        10 | params::PARAMED | loops::LOOPED
    ));
    assert!(Code::pack_params(&[], (vec![0], 1)).is_err());
    assert!(Code::pack_params(
        &[(Kind::LoopCount, 0, false, 0); params::MAX + 1],
        (vec![0], 1)
    )
    .is_err());
    assert!(Code::pack_params(
        &[(Kind::LoopCount, 0, false, 0)],
        (vec![0], 1 | tt_isa::ttinsn::FUSED)
    )
    .is_err());

    // Card-side negative controls on T1: malformed PARAMED headers panic role (`MoverError::ROLE`).
    let bad_cases: [(&str, Vec<u32>, u32, [u32; 4]); 7] = [
        (
            "param_count = 0",
            vec![0, 0x0000_0000],
            2 | params::PARAMED,
            [0; 4],
        ),
        (
            "param_count > MAX",
            vec![params::MAX as u32 + 1; params::MAX + 2],
            (params::MAX as u32 + 2) | params::PARAMED,
            [0; 4],
        ),
        (
            "invalid kind",
            vec![1, 3 << 28, 0],
            3 | params::PARAMED,
            [0; 4],
        ),
        (
            "word_idx >= code_len",
            vec![1, params::entry(Kind::ReplaceWord, 0, false, 5).unwrap(), 0],
            3 | params::PARAMED,
            [0; 4],
        ),
        (
            "loop_idx >= n_loops",
            vec![
                1,
                params::entry(Kind::LoopCount, 0, false, 1).unwrap(),
                1,
                loops::entry(0, 1, 1).unwrap(),
                0,
            ],
            5 | params::PARAMED | loops::LOOPED,
            [1, 0, 0, 0],
        ),
        (
            "LoopCount = 0",
            vec![
                1,
                params::entry(Kind::LoopCount, 0, false, 0).unwrap(),
                1,
                loops::entry(0, 1, 1).unwrap(),
                0,
            ],
            5 | params::PARAMED | loops::LOOPED,
            [0; 4],
        ),
        (
            "LoopCount > LOOP_COUNT_MAX",
            vec![
                1,
                params::entry(Kind::LoopCount, 0, false, 0).unwrap(),
                1,
                loops::entry(0, 1, 1).unwrap(),
                0,
            ],
            5 | params::PARAMED | loops::LOOPED,
            [params::LOOP_COUNT_MAX + 1, 0, 0, 0],
        ),
    ];
    for (name, words, len_word, args) in bad_cases {
        in_device(|d| {
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let dram = d.dram_grid(&w).unwrap();
            let t = tile(d, GATE_TILE.0, GATE_TILE.1);
            d.release_tensix_backend(&w, t).unwrap();
            let mut b =
                DataMover::start_on(d, &w, t, &dram, dm::Mover::B, tt_firmware_images::DM_B.1)
                    .unwrap();
            load_roles(d, &w);
            write_words(d, &w, CACHE_AT, &words);
            let res = run_t1_paramed(d, &w, &mut b, CACHE_AT, len_word, args, 2, false);
            assert!(
                matches!(res, Err(DmError::Mover(c)) if c == dm::MoverError::ROLE.word()),
                "{name}: expected ROLE refusal, got {res:?}"
            );
            b.stop(d, &w).unwrap();
        });
    }
}
