//! Operand reuse across cores (`docs/completed-plans/dataflow-compiler.md` F4b, H1; `tile_op::reuse`): the
//! units of a blocked product that read the same strip of `A` share its reads. A holder reads it
//! from GDDR and credits its readers; each reader copies it from the holder's L1 (`op::READ_L1`)
//! into the slots its own read would fill, credits the holder free, and reads only `B`. With `B`
//! shared too, the units that take the same columns share `B`'s strips the same way
//! (`record::GATHER_B_RESIDENT`), and a unit that copies both reads nothing from GDDR.
//!
//! The claims:
//! - **A shared product is the unshared one bit for bit**, ragged in every dimension, either
//!   operand transposed, at HiFi4 and LoFi, over signed zeros, subnormals, infinities and NaNs,
//!   with one holder a group and with two, `A` shared alone or with `B`, and with units left
//!   idle by `B`'s equal groups: the copies move bytes only.
//! - **Each unit leaves its credit words at zero** (`tt_isa::dm::CREDITS`), so a trace of a shared
//!   product replays as the eager product, again and again.
//! - **The negative control:** copies of either operand that read 16 bytes past their strip
//!   change the product.
//! - **A stalled shared product fails and leaves the session usable:** a reader that waits for a
//!   credit its holder never sends stalls the op until its deadline; the session recovers every
//!   unit (each mover restarted, its credit words zeroed), and the next shared product is the
//!   unshared one bit for bit with every credit word at zero. Silicon only: ttsim cannot recover
//!   a tile whose roles stalled inside a kernel (divergence row 16).
//!
//! - **One tile row of several rows** (W3's batched decode: `m` sequences a row,
//!   `tensor::thin_share`): a reader copies `A` once where `K` is whole and a chunk at a time
//!   where it is blocked; shared is unshared bit for bit, each row is its own one-row product bit
//!   for bit, BF16 `A` x BFP8 `B` and FP32 x BF16, 5, 8 and 32 rows; a misrouted copy changes it.
//!
//! What ttsim cannot show: its NoC requests complete before the next is issued (divergence row
//! 72), so a copy cannot race its holder's next read there. The pass's own model test
//! (`tile_op::reuse::tests`) interleaves the units at random and catches a holder that does not
//! wait for its copies; silicon runs the same products with real concurrency.
use tt_device::tlb::WindowKind;
use tt_isa::dm::{credit_word, CREDIT_WORDS};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{BlockStream, DramTensor, Pad, Reuse};
use tt_kernels::tile_op::reuse;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(units: usize, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(units: usize, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Values whose sums round, so a product's terms and order show in its bits, with the special
/// values sprinkled in.
fn values(n: usize, seed: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect();
    let special = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x007f_ffff),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
    ];
    for (i, s) in special.into_iter().enumerate() {
        v[(i * 977 + seed * 31) % n] = s;
    }
    v
}

fn same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: element {i}: {x} vs {y}");
    }
}

/// `op(A) @ op(B)` under `reuse`, and how many strips it copied.
#[allow(clippy::too_many_arguments)]
fn product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    at: bool,
    b: &DramTensor,
    bt: bool,
    fidelity: Fidelity,
    reuse_: Reuse,
) -> (Vec<f32>, u64) {
    s.set_operand_reuse(reuse_).unwrap();
    let before = reuse::copies();
    let out = s
        .matmul_dram(a, at, b, bt, SrcRoute::Tf32FromFp32, fidelity, BUDGET * 40)
        .unwrap();
    let v = s.download(&out).unwrap();
    s.free(out).unwrap();
    (v, reuse::copies() - before)
}

/// Every unit's op-level credit words.
fn credit_words<T: tt_device::Transport>(s: &mut Session<T>) -> Vec<[u32; CREDIT_WORDS as usize]> {
    s.sync().unwrap();
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let words = tiles
        .iter()
        .map(|&t| std::array::from_fn(|i| d.read32(&w, t, credit_word(i as u32) as u64).unwrap()))
        .collect();
    d.free_window(w);
    words
}

/// `[m, k, n]` on `units` in `[mb, kq, nb]` blocks with at most `holders` holders a group (and
/// `b_holders` a column group, `B` shared too), for each transpose and fidelity: shared equals
/// unshared, and something was shared.
fn case(
    units: usize,
    [m, k, n]: [usize; 3],
    block: [usize; 3],
    holders: usize,
    b_holders: Option<usize>,
) {
    with_session(units, |s| {
        s.set_block_stream(BlockStream::Fixed(block));
        for (at, bt, fidelity) in [
            (false, false, Fidelity::HiFi4),
            (true, false, Fidelity::HiFi4),
            (false, true, Fidelity::Lo),
        ] {
            let what = format!("[{m},{k}]@[{k},{n}] {block:?} on {units}, holders {holders}, {b_holders:?}, A^T {at}, B^T {bt}, {fidelity:?}");
            let (ar, ac) = if at { (k, m) } else { (m, k) };
            let (br, bc) = if bt { (n, k) } else { (k, n) };
            let a = s.upload(&values(ar * ac, 1), ar, ac).unwrap();
            let b = s.upload(&values(br * bc, 2), br, bc).unwrap();
            let (plain, none) = product(s, &a, at, &b, bt, fidelity, Reuse::Off);
            assert_eq!(none, 0, "{what}: unshared copies nothing");
            let reuse_ = Reuse::Pull { holders, b_holders };
            let (shared, copies) = product(s, &a, at, &b, bt, fidelity, reuse_);
            assert!(copies > 0, "{what}: nothing was shared");
            same(&plain, &shared, &what);
            assert!(
                credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
                "{what}: a credit word left counted"
            );
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}

/// Two block rows over four units: two groups of two, each a holder and a reader.
#[test]
fn a_shared_product_is_the_unshared_one_bit_for_bit() {
    case(4, [96, 256, 320], [2, 2, 3], 1, None);
}

/// Ragged in every dimension: the last block row of one tile row, a short last column block, and
/// `K`'s last tile partly padding.
#[test]
fn a_ragged_shared_product_is_the_unshared_one_bit_for_bit() {
    case(4, [72, 232, 300], [2, 2, 3], 1, None);
}

/// Two block rows over six units with two holders a group: each holder a reader of its own.
#[test]
fn two_holders_a_group_give_the_same_bits() {
    case(6, [64, 256, 416], [1, 2, 2], 2, None);
}

/// `B` shared too: two block rows over four units, two groups of two, so each unit holds or
/// copies each operand, and one copies both and reads nothing.
#[test]
fn a_product_sharing_both_operands_is_the_unshared_one_bit_for_bit() {
    case(4, [96, 256, 320], [2, 2, 3], 1, Some(1));
}

/// Both shared, ragged in every dimension.
#[test]
fn a_ragged_product_sharing_both_operands_is_the_unshared_one_bit_for_bit() {
    case(4, [72, 232, 300], [2, 2, 3], 1, Some(1));
}

/// `Reuse::Auto` unmeasured (the block `Auto`'s or fixed, not `Measured`): nothing is shared,
/// whatever the format (a pull is a measured choice, `step245`), and the product is the unshared
/// one bit for bit.
#[test]
fn auto_unmeasured_shares_nothing_and_gives_the_same_bits() {
    with_session(8, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 1]));
        let [m, k, n] = [64, 256, 416];
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let (auto, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Auto);
        assert_eq!(copies, 0, "Auto unmeasured pulled");
        same(&plain, &auto, "Auto");
    });
}

/// A shared product in a residency-planned capture (its plan pass, then the capture applying the
/// plan, whose write window is its own region): `|A| @ B`, then `|.|` of the product, so the
/// planner may keep the product's `A` or its result in L1. Its copies read the holders' slots
/// through the read window (`dm::L1Writes::reads`), the trace replays as the unshared chain bit
/// for bit, and once the capture ends the session's next product still shares.
#[test]
fn a_planned_capture_shares_and_leaves_the_session_sharing() {
    fn chain<T: tt_device::Transport>(
        s: &mut Session<T>,
        a: &DramTensor,
        b: &DramTensor,
    ) -> DramTensor {
        let abs = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::sfpu::ops::kind_sfpu::ABS,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let e = s.eltwise(abs, a, None).unwrap();
        let y = s
            .matmul_dram(
                &e,
                false,
                b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .unwrap();
        s.free(e).unwrap();
        let z = s.eltwise(abs, &y, None).unwrap();
        s.free(y).unwrap();
        z
    }
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let [m, k, n] = [96, 256, 320];
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        s.set_operand_reuse(Reuse::Off).unwrap();
        let z = chain(s, &a, &b);
        let plain = s.download(&z).unwrap();
        s.free(z).unwrap();
        let pull = Reuse::Pull {
            holders: 1,
            b_holders: None,
        };
        s.set_operand_reuse(pull).unwrap();
        s.begin_trace_plan_pass().unwrap();
        let z = chain(s, &a, &b);
        let id = s.end_trace().unwrap();
        s.free(z).unwrap();
        s.release_trace(id).unwrap();
        assert!(s.begin_trace_planned().unwrap(), "the chain is planned");
        let before = reuse::copies();
        let z = chain(s, &a, &b);
        let id = s.end_trace().unwrap();
        assert!(
            reuse::copies() > before,
            "the planned capture shared nothing"
        );
        for i in 0..2 {
            s.replay(id).unwrap();
            same(
                &plain,
                &s.download(&z).unwrap(),
                &format!("planned replay {i}"),
            );
        }
        assert!(
            credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
            "planned: a credit word left counted"
        );
        s.free(z).unwrap();
        s.release_trace(id).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let (after, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, pull);
        assert!(
            copies > 0,
            "the product after the planned capture shared nothing"
        );
        same(&plain, &after, "after the planned capture");
    });
}

/// A shared product one of whose units cannot take its programs is refused with nothing of it
/// queued: its partners do not wait for a unit that never runs, nothing is recovered, and a
/// trace captured before still replays. (Refused on the last unit after the others' lists were
/// queued, the partners waited until the run timed out and the recovery's reset made every
/// trace stale: a measured candidate's, `1795029493`.) Then, the unit's cache whole again, the
/// shared product is the unshared one bit for bit.
#[test]
fn a_shared_product_refused_on_one_unit_queues_nothing() {
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let a = s.upload(&values(96 * 256, 5), 96, 256).unwrap();
        let b = s.upload(&values(256 * 320, 6), 256, 320).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        s.begin_trace().unwrap();
        let kept = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .unwrap();
        let id = s.end_trace().unwrap();
        // The last unit's cache too small for any of its programs: a capture refuses them.
        s.limit_unit_program_cache(3, 1024).unwrap();
        let pull = Reuse::Pull {
            holders: 1,
            b_holders: None,
        };
        s.set_operand_reuse(pull).unwrap();
        let recovered = s.probe_recoveries();
        s.begin_trace().unwrap();
        let refused = s.matmul_dram(
            &a,
            false,
            &b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        );
        let ended = s.end_trace();
        assert!(
            refused.is_err() || ended.is_err(),
            "a unit that cannot take its programs refuses the capture"
        );
        if let Ok(z) = refused {
            let _ = s.free(z);
        }
        if let Ok(t) = ended {
            let _ = s.release_trace(t);
        }
        assert_eq!(s.probe_recoveries(), recovered, "nothing was recovered");
        s.limit_unit_program_cache(3, tt_isa::l1::PROGRAM_CACHE.len())
            .unwrap();
        s.set_operand_reuse(Reuse::Off).unwrap();
        s.replay(id).unwrap();
        same(&plain, &s.download(&kept).unwrap(), "the earlier trace");
        s.free(kept).unwrap();
        s.release_trace(id).unwrap();
        let (after, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, pull);
        assert!(copies > 0, "the product after the refusal shared nothing");
        same(&plain, &after, "after the refusal");
        assert!(
            credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
            "a credit word left counted"
        );
    });
}

/// Three block rows over seven units: groups of two and one unit idle, with two holders of
/// `B` a column group of three.
#[test]
fn equal_groups_leave_the_remainder_idle_and_give_the_same_bits() {
    case(7, [160, 256, 416], [2, 2, 2], 1, Some(2));
}

/// A trace of a shared product replays as its eager product, every time, and leaves every credit
/// word at zero.
#[test]
fn a_shared_product_replays_as_its_eager_product() {
    replays(Reuse::Pull {
        holders: 1,
        b_holders: None,
    });
}

/// [`a_shared_product_replays_as_its_eager_product`] with `B` shared too.
#[test]
fn a_product_sharing_both_operands_replays_as_its_eager_product() {
    replays(Reuse::Pull {
        holders: 1,
        b_holders: Some(1),
    });
}

fn replays(reuse_: Reuse) {
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let a = s.upload(&values(96 * 256, 3), 96, 256).unwrap();
        let b = s.upload(&values(256 * 320, 4), 256, 320).unwrap();
        let (eager, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, reuse_);
        assert!(copies > 0);
        s.begin_trace().unwrap();
        let c = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .unwrap();
        let id = s.end_trace().unwrap();
        for replay in 0..3 {
            s.replay(id).unwrap();
            s.sync().unwrap();
            same(
                &eager,
                &s.download(&c).unwrap(),
                &format!("replay {replay}"),
            );
            assert!(
                credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
                "replay {replay}: a credit word left counted"
            );
        }
        s.release_trace(id).unwrap();
        s.free(c).unwrap();
    });
}

/// The negative control: copies that read 16 bytes past their strip change the product.
#[test]
fn a_misrouted_copy_changes_the_product() {
    misrouted(None, reuse::probe_misroute);
}

/// The negative control for `B`: only `B`'s copies misrouted, with both operands shared.
#[test]
fn a_misrouted_copy_of_b_changes_the_product() {
    misrouted(Some(1), reuse::probe_misroute_b);
}

fn misrouted(b_holders: Option<usize>, probe: fn(bool)) {
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let a = s.upload(&values(96 * 256, 5), 96, 256).unwrap();
        let b = s.upload(&values(256 * 320, 6), 256, 320).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        probe(true);
        let (shared, copies) = product(
            s,
            &a,
            false,
            &b,
            false,
            Fidelity::HiFi4,
            Reuse::Pull {
                holders: 1,
                b_holders,
            },
        );
        probe(false);
        assert!(copies > 0);
        assert!(
            plain
                .iter()
                .zip(&shared)
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            "a misrouted copy left the product unchanged"
        );
    });
}

/// A shared product whose readers wait for one credit more than their holders send fails by its
/// deadline; then the session runs the same product shared, bit for bit, every credit word at zero.
/// Silicon only: the stalled units' roles wait inside their kernels, and recovering such a tile
/// takes the backend pulse ttsim does not model (`docs/learnings/ttsim-divergence.md` row 16).
#[cfg(feature = "silicon")]
#[test]
fn a_stalled_shared_product_leaves_the_session_usable() {
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let a = s.upload(&values(96 * 256, 9), 96, 256).unwrap();
        let b = s.upload(&values(256 * 320, 10), 256, 320).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let both = Reuse::Pull {
            holders: 1,
            b_holders: Some(1),
        };
        s.set_operand_reuse(both).unwrap();
        reuse::probe_overwait(true);
        let stalled = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .and_then(|out| s.sync().map(|_| out));
        reuse::probe_overwait(false);
        assert!(stalled.is_err(), "a reader waiting past its credits stalls");
        let (shared, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, both);
        assert!(copies > 0);
        same(&plain, &shared, "after a stalled shared product");
        assert!(
            credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
            "a credit word left counted after recovery"
        );
    });
}

/// The control for `step394_hyper_boundary::a_withheld_credit_fails_by_name`: a stalled shared
/// product, then an upload and its download as the first work since (that gate's first work, which
/// waited out its deadline after a stalled hyper boundary in run `1797922223`). If this recovers
/// and that does not, the hyper boundary leaves something behind; if neither does, the session's
/// recovery does not take before an upload. Silicon only, as its sibling above.
#[cfg(feature = "silicon")]
#[test]
fn a_stalled_shared_product_then_an_upload() {
    with_session(4, |s| {
        s.set_block_stream(BlockStream::Fixed([2, 2, 3]));
        let a = s.upload(&values(96 * 256, 9), 96, 256).unwrap();
        let b = s.upload(&values(256 * 320, 10), 256, 320).unwrap();
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let both = Reuse::Pull {
            holders: 1,
            b_holders: Some(1),
        };
        s.set_operand_reuse(both).unwrap();
        reuse::probe_overwait(true);
        let stalled = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .and_then(|out| s.sync().map(|_| out));
        reuse::probe_overwait(false);
        assert!(stalled.is_err(), "a reader waiting past its credits stalls");
        let t = std::time::Instant::now();
        let probe = values(64 * 64, 11);
        let round = s.upload(&probe, 64, 64).and_then(|x| s.download(&x));
        // Bit for bit: the probe holds NaN, which `==` never matches (run `1797928907` read a
        // right round trip as wrong data that way).
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        println!(
            "VERDICT step244 an upload after a stalled shared product: {} ({:.1} s)",
            match &round {
                Ok(got) if bits(got) == bits(&probe) => "recovered".to_string(),
                Ok(_) => "recovered, wrong data".to_string(),
                Err(e) => format!(
                    "failed: {}",
                    e.to_string().chars().take(300).collect::<String>()
                ),
            },
            t.elapsed().as_secs_f64()
        );
        same(&round.unwrap(), &probe, "the round trip after a stall");
        let (shared, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, both);
        same(
            &plain,
            &shared,
            "after a stalled shared product and an upload",
        );
    });
}

/// H1's product on every tile, shared, against unshared: the scale the bench runs at.
#[cfg(feature = "silicon")]
#[test]
#[ignore = "a probe: cargo xtask silicon --filter step244_operand_reuse::every_tile"]
fn every_tile_h1_product_is_the_unshared_one() {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        let [m, k, n] = std::env::var("TT_REUSE_SHAPE").map_or([2048, 2048, 16384], |v| {
            let d: Vec<usize> = v.split(',').map(|x| x.trim().parse().unwrap()).collect();
            [d[0], d[1], d[2]]
        });
        let a = s.upload(&values(m * k, 7), m, k).unwrap();
        let b = s.upload(&values(k * n, 8), k, n).unwrap();
        let (plain, _) = product(&mut s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let holders = std::env::var("TT_REUSE_HOLDERS").map_or(1, |v| v.parse().unwrap());
        let b_holders = std::env::var("TT_REUSE_B_HOLDERS")
            .ok()
            .map(|v| v.parse().unwrap());
        let t0 = std::time::Instant::now();
        s.set_operand_reuse(Reuse::Pull { holders, b_holders })
            .unwrap();
        let before = reuse::copies();
        let out = s.matmul_dram(
            &a,
            false,
            &b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        );
        eprintln!(
            "shared: {:?} after {:?}, {} copies",
            out.as_ref().err(),
            t0.elapsed(),
            reuse::copies() - before
        );
        if out.is_err() {
            // Each unit's actors' wait reasons (B, T0-T2, NC) and its credit words, by pattern.
            let tiles = s.tiles();
            let d = s.device();
            let w = d.alloc_window(WindowKind::TwoMib).unwrap();
            let mut seen: std::collections::BTreeMap<String, Vec<usize>> = Default::default();
            for (u, &t) in tiles.iter().enumerate() {
                let reasons: Vec<u32> = (0..5)
                    .map(|a| {
                        d.read32(&w, t, tt_isa::dataflow::WAIT_REASON + 4 * a)
                            .unwrap()
                    })
                    .collect();
                let words: Vec<u32> = (0..CREDIT_WORDS)
                    .map(|i| d.read32(&w, t, credit_word(i) as u64).unwrap())
                    .collect();
                seen.entry(format!("reasons {reasons:?} words {words:?}"))
                    .or_default()
                    .push(u);
            }
            d.free_window(w);
            for (k, units) in seen {
                eprintln!("STALL {k}: units {units:?}");
            }
        }
        let out = out.unwrap();
        same(&plain, &s.download(&out).unwrap(), "every tile");
    }) {
        panic!("{e}");
    }
}

/// `vals` as an activation in `format` (FP32, or BF16 rounded to nearest even and zero-padded,
/// as a model's BF16 activations are), and the values it holds.
fn activation<T: tt_device::Transport>(
    s: &mut Session<T>,
    format: TileFormat,
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> DramTensor {
    match format {
        TileFormat::FP32 => s.upload(vals, rows, cols).unwrap(),
        TileFormat::BF16 => {
            let bits: Vec<u16> = vals.iter().map(|&v| bf16_bits(v)).collect();
            DramTensor::from_bf16(s.upload_bf16(&bits, rows, cols).unwrap(), Pad::Zero)
        }
        f => panic!("an activation in {f:?}"),
    }
}

/// `v` rounded to BF16, nearest even (a NaN kept quiet).
fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// `vals` as a weight in `format` (BF16 laid as stored weights are, or BFP8 from finite values).
fn weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    format: TileFormat,
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> DramTensor {
    match format {
        TileFormat::FP32 => s.upload(vals, rows, cols).unwrap(),
        TileFormat::BF16 => {
            let bits: Vec<u16> = vals.iter().map(|&v| bf16_bits(v)).collect();
            s.upload_bf16_weight(&bits, rows, cols).unwrap()
        }
        f => {
            let finite: Vec<f32> = vals
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 })
                .collect();
            let w = s.upload(&finite, rows, cols).unwrap();
            let t = s
                .store_bfp(&w, BfpFormat::of(f).expect("a BFP format"))
                .unwrap();
            s.free(w).unwrap();
            t
        }
    }
}

/// A one-tile-row product of `m` rows (W3's batched decode, `docs/plans/batched-decode.md` P1:
/// `m` sequences, one a row) on `units`, `K` whole or blocked to `k_block` tiles (`down`'s
/// `KBlocks`), `A` in `a_format` and `B` in `b_format`, its `A` pulled from `holders` holders
/// (`tensor::thin_share`). The claims:
/// - shared, it is the unshared product bit for bit, and something was copied;
/// - each of the `rows` checked is that row's product alone (`m` = 1, batch 1's path) bit for
///   bit: a batch keeps every sequence its batch-1 result;
/// - a trace of it replays as the eager product, and every credit word ends at zero.
#[allow(clippy::too_many_arguments)]
fn thin_case(
    units: usize,
    [m, k, n]: [usize; 3],
    k_block: Option<usize>,
    holders: usize,
    a_format: TileFormat,
    b_format: TileFormat,
    rows: &[usize],
) {
    with_session(units, |s| {
        s.set_matmul_k_block_limit(k_block.and_then(std::num::NonZeroUsize::new));
        let what = format!(
            "[{m},{k}]@[{k},{n}] K block {k_block:?} on {units}, {holders} holders, A {a_format:?} \
             B {b_format:?}"
        );
        let av = values(m * k, 1);
        let a = activation(s, a_format, &av, m, k);
        let b = weight(s, b_format, &values(k * n, 2), k, n);
        let (plain, none) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        assert_eq!(none, 0, "{what}: unshared copies nothing");
        let pull = Reuse::Pull {
            holders,
            b_holders: None,
        };
        let (shared, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, pull);
        assert!(copies > 0, "{what}: nothing was shared");
        same(&plain, &shared, &what);
        assert!(
            credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
            "{what}: a credit word left counted"
        );
        for &r in rows {
            let row = activation(s, a_format, &av[r * k..(r + 1) * k], 1, k);
            let (alone, _) = product(s, &row, false, &b, false, Fidelity::HiFi4, pull);
            same(
                &shared[r * n..(r + 1) * n],
                &alone,
                &format!("{what}: row {r} against its one-row product"),
            );
            s.free(row).unwrap();
        }
        s.set_operand_reuse(pull).unwrap();
        s.begin_trace().unwrap();
        let c = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .unwrap();
        let id = s.end_trace().unwrap();
        for i in 0..2 {
            s.replay(id).unwrap();
            same(
                &plain,
                &s.download(&c).unwrap(),
                &format!("{what}: replay {i}"),
            );
        }
        assert!(
            credit_words(s).iter().all(|w| w.iter().all(|&x| x == 0)),
            "{what}: a credit word left counted after the replays"
        );
        s.free(c).unwrap();
        s.release_trace(id).unwrap();
        s.set_matmul_k_block_limit(None);
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
}

/// 32 sequences (the performance contract's BF16 `A` x BFP8 `B`), `K` whole: each unit holds `A`
/// across its columns, a reader copies it once. Rows across both faces and both halves of a
/// face.
#[test]
fn a_thin_product_shares_a_and_keeps_each_row_its_one_row_product() {
    thin_case(
        8,
        [32, 512, 1024],
        None,
        3,
        TileFormat::BF16,
        TileFormat::BFP8,
        &[0, 7, 8, 15, 16, 31],
    );
}

/// 8 and 5 sequences (`LiveRows`: a product computes 8 rows), FP32 `A` x BF16 `B` (the reference
/// contract's), ragged in `K` and `N`, with fewer column tiles than units.
#[test]
fn a_ragged_thin_product_shares_a_and_keeps_each_row_its_one_row_product() {
    thin_case(
        8,
        [8, 256, 576],
        None,
        2,
        TileFormat::FP32,
        TileFormat::BF16,
        &[0, 3, 7],
    );
    thin_case(
        6,
        [5, 232, 600],
        None,
        1,
        TileFormat::FP32,
        TileFormat::BF16,
        &[0, 1, 2, 3, 4],
    );
}

/// `K` blocked (`down`'s `KBlocks`, partials through GDDR): `A` a strip a chunk, each holder
/// waiting for its readers' copies before it gathers the next chunk.
#[test]
fn a_thin_product_with_k_blocked_shares_a_bit_for_bit() {
    thin_case(
        8,
        [32, 512, 1024],
        Some(4),
        3,
        TileFormat::BF16,
        TileFormat::BFP8,
        &[0, 9, 31],
    );
    thin_case(
        5,
        [7, 1000, 300],
        Some(8),
        2,
        TileFormat::FP32,
        TileFormat::BF16,
        &[0, 6],
    );
}

/// The negative control of the one-tile-row products: each copy of `A` read 16 bytes past its
/// strip changes the product.
#[test]
fn a_thin_product_s_misrouted_copy_changes_it() {
    with_session(8, |s| {
        let [m, k, n] = [32, 512, 1024];
        let a = activation(s, TileFormat::BF16, &values(m * k, 1), m, k);
        let b = weight(s, TileFormat::BFP8, &values(k * n, 2), k, n);
        let (plain, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        let pull = Reuse::Pull {
            holders: 3,
            b_holders: None,
        };
        reuse::probe_misroute(true);
        let (wrong, copies) = product(s, &a, false, &b, false, Fidelity::HiFi4, pull);
        reuse::probe_misroute(false);
        assert!(copies > 0);
        assert!(
            plain
                .iter()
                .zip(&wrong)
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            "a misrouted copy left the product unchanged"
        );
        let (right, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, pull);
        same(&plain, &right, "after the misroute");
    });
}

/// A one-tile-row product of `m` rows run as 2-D blocks of one tile row, `K` streamed in chunks
/// with its partials in L1 (`tensor::BlockStream::Fixed`, `block` = `[1, kq, nb]`: review D1,
/// `docs/plans/kernel-ceiling-and-l2-graph.md`), against the paths it runs today (`Blocks`, or
/// `KBlocks` with `K` blocked to `k_block`). The claims:
/// - it is today's product bit for bit;
/// - each of the `rows` checked is that row's product alone (`m` = 1: the packed row, streamed)
///   bit for bit, so a batch keeps every sequence its batch-1 result;
/// - a trace of it replays as the eager product;
/// - the negative control: its chunks accumulated last first change it, which also shows the
///   blocked path ran (the probe reaches no other schedule).
#[allow(clippy::too_many_arguments)]
fn thin_block_case(
    units: usize,
    [m, k, n]: [usize; 3],
    block: [usize; 3],
    k_block: Option<usize>,
    a_format: TileFormat,
    b_format: TileFormat,
    rows: &[usize],
) {
    with_session(units, |s| {
        let what = format!(
            "[{m},{k}]@[{k},{n}] as {block:?} on {units} (today's K block {k_block:?}), \
             A {a_format:?} B {b_format:?}"
        );
        let av = values(m * k, 3);
        let a = activation(s, a_format, &av, m, k);
        let b = weight(s, b_format, &values(k * n, 4), k, n);
        s.set_block_stream(BlockStream::Off);
        s.set_matmul_k_block_limit(k_block.and_then(std::num::NonZeroUsize::new));
        let (today, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        s.set_matmul_k_block_limit(None);
        s.set_block_stream(BlockStream::Fixed(block));
        let (blocked, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        same(&today, &blocked, &what);
        tt_kernels::tensor::probe_reverse_chunks(true);
        let (reversed, _) = product(s, &a, false, &b, false, Fidelity::HiFi4, Reuse::Off);
        tt_kernels::tensor::probe_reverse_chunks(false);
        assert!(
            today
                .iter()
                .zip(&reversed)
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            "{what}: chunks accumulated last first left the product unchanged (not blocked?)"
        );
        for &r in rows {
            let row = activation(s, a_format, &av[r * k..(r + 1) * k], 1, k);
            let (alone, _) = product(s, &row, false, &b, false, Fidelity::HiFi4, Reuse::Off);
            same(
                &blocked[r * n..(r + 1) * n],
                &alone,
                &format!("{what}: row {r} against its one-row product"),
            );
            s.free(row).unwrap();
        }
        s.begin_trace().unwrap();
        let c = s
            .matmul_dram(
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                BUDGET * 40,
            )
            .unwrap();
        let id = s.end_trace().unwrap();
        for i in 0..2 {
            s.replay(id).unwrap();
            same(
                &today,
                &s.download(&c).unwrap(),
                &format!("{what}: replay {i}"),
            );
        }
        s.free(c).unwrap();
        s.release_trace(id).unwrap();
        s.set_block_stream(BlockStream::Off);
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
}

/// 32 and 17 sequences, BF16 `A` x BFP8 `B` (the performance contract's), `K` long enough that
/// one row is packed and streamed (`K` = 1,280, 40 tiles): blocks of one and of three columns,
/// against `K` whole and `K` blocked (`down`'s `KBlocks`).
#[test]
fn a_thin_product_in_streamed_blocks_keeps_each_row_its_one_row_product() {
    thin_block_case(
        4,
        [32, 1280, 192],
        [1, 10, 1],
        None,
        TileFormat::BF16,
        TileFormat::BFP8,
        &[0, 7, 8, 15, 16, 31],
    );
    thin_block_case(
        4,
        [17, 1280, 192],
        [1, 4, 3],
        Some(10),
        TileFormat::BF16,
        TileFormat::BFP8,
        &[0, 16],
    );
}

/// 8 and 2 sequences (`LiveRows`), FP32 `A` x BF16 `B` (the reference contract's), ragged in `K`
/// and `N`.
#[test]
fn a_ragged_thin_product_in_streamed_blocks_keeps_each_row_its_one_row_product() {
    thin_block_case(
        3,
        [8, 1100, 100],
        [1, 7, 2],
        Some(5),
        TileFormat::FP32,
        TileFormat::BF16,
        &[0, 3, 7],
    );
    thin_block_case(
        3,
        [2, 1100, 100],
        [1, 7, 1],
        None,
        TileFormat::FP32,
        TileFormat::BF16,
        &[0, 1],
    );
}
