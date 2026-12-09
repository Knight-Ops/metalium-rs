//! C4 of `docs/plans/inkling-loop.md`: a mixture of experts' glue between its routed `up` and
//! `down` products -- `act(g, u).reshape([t, k, ff]) * w.reshape([t, k, 1])` and the reshape back
//! to `[t, k ff]` (`tt_models::moe::routed_experts`) -- as one element-wise op on the card, its
//! weights a **column-block operand** (`tt_kernels::tile_op::eltwise_spread`, spread by
//! `tt_kernels::tensor::spread_cols`), its one-row result's packed twin read by `down`.
//!
//! The claims, on ttsim:
//! - **The op.** `Session::eltwise3_spread` over an operand spread from `[rows, k]` is the
//!   specification model's run of the same-shape program over that operand spread on the host
//!   (`sfpu::ops::reference_op`), bit for bit: `MUL` with the blocks as `B`, `MUL_ADD` with them
//!   as `C`, at 1, 5, 32 and 40 rows (one tile row, row-limited, whole, and two tile rows), blocks
//!   of 1 to 4 tiles, signed zeros, subnormals, infinities, NaNs and extremes in both operands.
//!   The spread itself holds each row's value in every column of its block's tile.
//! - **The layer.** The model's MoE layer (`tt_models::inkling::moe_experts`, routed) on `burn_tt::Tt`
//!   (burn-fusion's element-wise graph, `burn_tt::fusion::dag`) is the same layer on `TtBackend`
//!   (each op as itself: the activation's ops, the broadcast product, the reshapes) bit for bit,
//!   eagerly and traced, at 1 token and 5 (several rows through each routed product), with the
//!   experts' blocks 2 tiles wide (`down`'s `A` 4 tiles) and 16 (32 tiles: a packed twin, which
//!   `down` reads instead of packing). The capture runs the glue as one op: no repack, no
//!   separate product or reshape, the spread riding in `up`'s entry; with `TT_COLUMN_BLOCKS` off
//!   it is the old ops again, and the same bits. The entries are printed (MEASURE).
//! - **Two cards.** The layer with its experts dealt by expert over ttsim's two chips
//!   (`burn_tt::tp`, the halves' layout) on `Tt`, eagerly and traced, is one card's `TtBackend`
//!   layer bit for bit, at 1 token and 5.
//! - **Negative control.** The spread one block off (`tensor::probe_spread_rotated`) changes the
//!   op's result and the layer's.

#![cfg(not(feature = "silicon"))]

use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_device::Device;
use tt_kernels::kind;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::{self, kind_sfpu, Broadcast};
use tt_kernels::tensor::Eltwise;
use tt_models::inkling::{moe_experts, Inkling, InklingConfig, Routing, TOY};
use tt_tests::tp::fractions;
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

fn floats(seed: u64, n: usize) -> Vec<f32> {
    const SPECIAL: [f32; 9] = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        -1.0e-40,
        1.0e-39,
        f32::MIN_POSITIVE,
    ];
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 7 == 3 {
                return SPECIAL[(s >> 59) as usize % SPECIAL.len()];
            }
            let scale = [1.0e-3f32, 1.0, 37.0][i % 3];
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

fn with_session(f: impl FnOnce(&mut Session<LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open().unwrap();
        let dev = Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(4),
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

#[test]
fn a_column_block_operand_is_the_operand_spread_on_the_host() {
    with_session(|s| {
        for (rows, k, by) in [(1usize, 8usize, 2usize), (5, 3, 4), (32, 2, 1), (40, 3, 2)] {
            let cols = k * by * 32;
            let label = format!("[{rows}, {cols}] with [{rows}, {k}] blocks of {by} tiles");
            let seed = (rows * 100 + k * 10 + by) as u64;
            let (x, y, w) = (
                floats(seed, rows * cols),
                floats(seed + 1, rows * cols),
                floats(seed + 2, rows * k),
            );
            // Each row's block value at every column of its block.
            let spread: Vec<f32> = (0..rows * cols)
                .map(|i| w[(i / cols) * k + (i % cols) / (by * 32)])
                .collect();
            let (ta, tb, tw) = (
                s.upload(&x, rows, cols).unwrap(),
                s.upload(&y, rows, cols).unwrap(),
                s.upload(&w, rows, k).unwrap(),
            );
            let blocks = s.spread_cols(&tw).unwrap();
            let rt = rows.div_ceil(32);
            assert_eq!((blocks.rows, blocks.cols), (rt * k * 32, 32), "{label}");
            let laid = s.download(&blocks).unwrap();
            for i in 0..rt {
                for j in 0..k {
                    for r in 0..32.min(rows - 32 * i) {
                        let row = &laid[((i * k + j) * 32 + r) * 32..][..32];
                        let want = w[(32 * i + r) * k + j].to_bits();
                        assert!(
                            row.iter().all(|v| v.to_bits() == want),
                            "{label}: the spread's tile {} row {r}",
                            i * k + j
                        );
                    }
                }
            }
            // `MUL`, the blocks as `B`.
            let want = ops::reference_op(
                kind::MUL,
                [0.0; 2],
                Broadcast::None,
                &[&x, &spread],
                rows,
                cols,
            );
            let got = s
                .eltwise3_spread(op(kind::MUL), &ta, Some(&blocks), None, [by, 0])
                .unwrap();
            assert_eq!(
                bits(&s.download(&got).unwrap()),
                bits(&want),
                "{label}: MUL"
            );
            s.free(got).unwrap();
            // `MUL_ADD` (`c + a b`), the blocks as `C`.
            let want = ops::reference_op(
                kind_sfpu::MUL_ADD,
                [0.0; 2],
                Broadcast::None,
                &[&x, &y, &spread],
                rows,
                cols,
            );
            let got = s
                .eltwise3_spread(
                    op(kind_sfpu::MUL_ADD),
                    &ta,
                    Some(&tb),
                    Some(&blocks),
                    [0, by],
                )
                .unwrap();
            assert_eq!(
                bits(&s.download(&got).unwrap()),
                bits(&want),
                "{label}: MUL_ADD"
            );
            s.free(got).unwrap();
            // Negative control: the spread one block off.
            if k > 1 {
                tt_kernels::tensor::probe_spread_rotated(true);
                let off = s.spread_cols(&tw).unwrap();
                tt_kernels::tensor::probe_spread_rotated(false);
                let got = s
                    .eltwise3_spread(op(kind::MUL), &ta, Some(&off), None, [by, 0])
                    .unwrap();
                let want = ops::reference_op(
                    kind::MUL,
                    [0.0; 2],
                    Broadcast::None,
                    &[&x, &spread],
                    rows,
                    cols,
                );
                assert_ne!(
                    bits(&s.download(&got).unwrap()),
                    bits(&want),
                    "{label}: the spread one block off went unseen"
                );
                s.free(got).unwrap();
                s.free(off).unwrap();
            }
            // Refused by name: blocks that do not divide the tile columns.
            if by > 1 {
                let e = s
                    .eltwise3_spread(op(kind::MUL), &ta, Some(&blocks), None, [by + 1, 0])
                    .unwrap_err();
                assert!(e.to_string().contains("column-block"), "{label}: {e}");
            }
            for t in [ta, tb, tw, blocks] {
                s.free(t).unwrap();
            }
        }
        println!(
            "MEASURE column blocks: 4 shapes, MUL and MUL_ADD bit for bit the spread on the host"
        );
    });
}

/// The toy MoE layer: 8 experts, 2 a token, `ff` wide each (the halves' layout on two cards).
fn config(ff: usize, halves: bool) -> InklingConfig {
    InklingConfig {
        experts: 8,
        top_k: 2,
        expert_ff: ff,
        expert_halves: halves,
        ..TOY
    }
    .prelude(1)
}

const CHOSEN: [[i32; 2]; 5] = [[0, 3], [5, 6], [1, 6], [2, 4], [0, 3]];

fn routing<B: burn::tensor::backend::Backend>(t: usize, d: &B::Device) -> Routing<B> {
    let flat: Vec<i32> = CHOSEN[..t].iter().flatten().copied().collect();
    Routing {
        ids: Tensor::<B, 2, Int>::from_data(TensorData::new(flat, [t, 2]), d),
        weights: Tensor::<B, 2>::from_data(TensorData::new(fractions(24, t * 2), [t, 2]), d),
        experts: 8,
    }
}

fn x_in<B: burn::tensor::backend::Backend>(
    cfg: &InklingConfig,
    t: usize,
    d: &B::Device,
) -> Tensor<B, 2> {
    Tensor::<B, 2>::from_data(
        TensorData::new(fractions(23, t * cfg.hidden), [t, cfg.hidden]),
        d,
    )
}

/// The layer's bits, eagerly.
fn eager<B: burn::tensor::backend::Backend>(
    cfg: &InklingConfig,
    model: &Inkling<B>,
    t: usize,
    d: &B::Device,
) -> Vec<u32> {
    let y = moe_experts(
        cfg,
        model.moe(0),
        None,
        x_in::<B>(cfg, t, d),
        &routing::<B>(t, d),
    );
    bits(&y.into_data().to_vec::<f32>().unwrap())
}

/// The layer on `Tt` traced: its bits, and each entry's ops and lists (an entry the ops between
/// two barriers).
fn traced(
    cfg: &InklingConfig,
    model: &Inkling<burn_tt::Tt>,
    t: usize,
    d: &burn_tt::TtDevice,
) -> (Vec<u32>, Vec<(String, String)>) {
    type B = burn_tt::Tt;
    let x = x_in::<B>(cfg, t, d);
    let r = routing::<B>(t, d);
    let input = burn_tt::resolve_float_tensor(&x.clone().into_primitive().tensor());
    let (trace, out) = burn_tt::TracedInference::capture(&[&input], || {
        let y = moe_experts(cfg, model.moe(0), None, x.clone(), &r);
        vec![burn_tt::resolve_float_tensor(&y.into_primitive().tensor())]
    })
    .unwrap();
    let ops = trace.ops().unwrap();
    assert!(
        ops.iter().all(|o| o.barrier),
        "every entry ends in a barrier"
    );
    let entries = ops
        .iter()
        .map(|o| (o.label.to_string(), o.what.to_string()))
        .collect();
    (bits(out[0].as_f32().unwrap()), entries)
}

/// A file the forked children write and the test reads, named by the test's own process (a
/// child's id is its own).
fn saved(name: &str) -> std::path::PathBuf {
    static PARENT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let parent = *PARENT.get_or_init(std::process::id);
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step308_{name}_{parent}.bin"))
}

fn save(name: &str, rows: &[Vec<u32>]) {
    let len = rows.iter().map(Vec::len).collect::<Vec<_>>();
    let mut bytes: Vec<u8> = (len.len() as u32).to_le_bytes().to_vec();
    for (n, r) in len.iter().zip(rows) {
        bytes.extend((*n as u32).to_le_bytes());
        bytes.extend(r.iter().flat_map(|w| w.to_le_bytes()));
    }
    std::fs::write(saved(name), bytes).unwrap();
}

fn load(name: &str) -> Vec<Vec<u32>> {
    let b = std::fs::read(saved(name)).unwrap();
    let _ = std::fs::remove_file(saved(name));
    let words: Vec<u32> = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut at = 1;
    (0..words[0])
        .map(|_| {
            let n = words[at] as usize;
            at += 1 + n;
            words[at - n..at].to_vec()
        })
        .collect()
}

fn device_config() -> tt_tests::burn_device::Config {
    tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    }
}

fn count(entries: &[(String, String)], what: &str) -> usize {
    entries.iter().map(|(_, w)| w.matches(what).count()).sum()
}

#[test]
fn the_moe_glue_is_one_op_bit_for_bit() {
    let _ = saved("");
    for ff in [64usize, 512] {
        let cfg = config(ff, false);
        let host = tt_ttsim::outside_fork(|| Inkling::<Flex>::new(&cfg, &FlexDevice));
        // The old path (`TT_COLUMN_BLOCKS` off), in a process of its own: its traced entries.
        tt_tests::burn_device::with_device(device_config(), |d| {
            tt_kernels::tensor::set_column_blocks(false);
            let fused = host.copied_to::<burn_tt::Tt>(&d);
            let mut rows = Vec::new();
            for t in [1usize, 5] {
                let (got, entries) = traced(&cfg, &fused, t, &d);
                rows.push(got);
                rows.push(vec![
                    entries.len() as u32,
                    count(&entries, "packed row") as u32,
                ]);
                assert!(
                    count(&entries, "native repack") > 0,
                    "ff {ff}, {t} tokens: the old path's repacks"
                );
            }
            save("old", &rows);
        });
        let old = load("old");
        tt_tests::burn_device::with_device(device_config(), |d| {
            let plain = host.copied_to::<burn_tt::TtBackend>(&d);
            let fused = host.copied_to::<burn_tt::Tt>(&d);
            for (n, t) in [1usize, 5].into_iter().enumerate() {
                let what = format!("ff {ff}, {t} tokens");
                let want = eager(&cfg, &plain, t, &d);
                assert!(want.iter().any(|&w| w != 0), "{what}: a result");
                burn_tt::fusion::reset_fusion_counters();
                assert_eq!(eager(&cfg, &fused, t, &d), want, "{what}: Tt eagerly");
                assert!(
                    burn_tt::fusion::fused_count("tt_chain_blocks") > 0,
                    "{what}: the glue ran as one op over column blocks"
                );
                let (got, entries) = traced(&cfg, &fused, t, &d);
                assert_eq!(got, want, "{what}: Tt traced");
                assert_eq!(old[2 * n], want, "{what}: Tt traced, the old path");
                for gone in ["native repack", "block copy"] {
                    assert_eq!(count(&entries, gone), 0, "{what}: {gone} in {entries:?}");
                }
                assert!(
                    entries
                        .iter()
                        .all(|(l, _)| !l.contains("float_mul") && !l.contains("float_reshape")),
                    "{what}: a separate product or reshape in {entries:?}"
                );
                assert_eq!(count(&entries, "column spread"), 1, "{what}: {entries:?}");
                let [old_entries, old_packs] = [old[2 * n + 1][0], old[2 * n + 1][1]];
                let packs = count(&entries, "packed row") as u32;
                // One row of 32 tiles: `down` reads the glue's packed twin.
                if t == 1 && 2 * ff / 32 >= tt_kernels::session::PACKED_A_K_TILES {
                    assert_eq!(
                        packs + 1,
                        old_packs,
                        "{what}: down's packing in {entries:?}"
                    );
                } else {
                    assert_eq!(packs, old_packs, "{what}: {entries:?}");
                }
                assert!((entries.len() as u32) < old_entries, "{what}");
                println!(
                    "MEASURE moe glue: {what}: {} entries traced ({old_entries} with \
                     TT_COLUMN_BLOCKS=0), {packs} packed rows ({old_packs}); bit for bit TtBackend",
                    entries.len()
                );
                for (l, w) in &entries {
                    println!("  {l:48} {w}");
                }
            }
            // Negative control: the spread one block off.
            tt_kernels::tensor::probe_spread_rotated(true);
            let off = eager(&cfg, &fused, 1, &d);
            tt_kernels::tensor::probe_spread_rotated(false);
            assert_ne!(
                off,
                eager(&cfg, &plain, 1, &d),
                "ff {ff}: the spread one block off went unseen"
            );
        });
    }
}

#[test]
fn on_two_cards_the_moe_glue_is_one_op_bit_for_bit() {
    let _ = saved("");
    let cfg = config(64, true);
    let host = tt_ttsim::outside_fork(|| Inkling::<Flex>::new(&cfg, &FlexDevice));
    // One card's layer, each op as itself: the oracle.
    tt_tests::burn_device::with_device(device_config(), |d| {
        let plain = host.copied_to::<burn_tt::TtBackend>(&d);
        save(
            "one_card",
            &[eager(&cfg, &plain, 1, &d), eager(&cfg, &plain, 5, &d)],
        );
    });
    let oracle = load("one_card");
    // The old path on two cards (`TT_COLUMN_BLOCKS` off): its entries.
    if let Err(e) = fork_scope(|| {
        tt_kernels::tensor::set_column_blocks(false);
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        let fused = host
            .copied_to::<burn_tt::Tt>(&d)
            .place_experts()
            .expect("dealt");
        let mut rows = Vec::new();
        for (n, t) in [1usize, 5].into_iter().enumerate() {
            let (got, entries) = traced(&cfg, &fused, t, &d);
            assert_eq!(got, oracle[n], "two cards, {t} tokens, the old path");
            rows.push(vec![entries.len() as u32]);
        }
        save("two_cards_old", &rows);
    }) {
        panic!("{e}");
    }
    let old = load("two_cards_old");
    if let Err(e) = fork_scope(|| {
        let d = burn_tt::TtDevice::new(0);
        let _guard = attach_tp();
        let fused = host
            .copied_to::<burn_tt::Tt>(&d)
            .place_experts()
            .expect("dealt");
        for (n, t) in [1usize, 5].into_iter().enumerate() {
            burn_tt::fusion::reset_fusion_counters();
            assert_eq!(
                eager(&cfg, &fused, t, &d),
                oracle[n],
                "two cards, {t} tokens, eagerly"
            );
            assert!(
                burn_tt::fusion::fused_count("tt_chain_blocks") > 0,
                "two cards, {t} tokens"
            );
            let (got, entries) = traced(&cfg, &fused, t, &d);
            assert_eq!(got, oracle[n], "two cards, {t} tokens, traced");
            assert_eq!(count(&entries, "native repack"), 0, "{entries:?}");
            assert!((entries.len() as u32) < old[n][0], "two cards, {t} tokens");
            println!(
                "MEASURE moe glue: two cards, {t} tokens: {} entries traced ({} with \
                 TT_COLUMN_BLOCKS=0), bit for bit one card's",
                entries.len(),
                old[n][0]
            );
        }
    }) {
        panic!("{e}");
    }
}

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0 (`step302`'s).
fn attach_tp() -> burn_tt::AttachGuard {
    use burn_tt::tp::TpEngine;
    use tt_isa::eth::Ethernet;
    use tt_kernels::link::Link;
    use tt_kernels::matmul::{Fidelity, SrcRoute};
    use tt_kernels::mesh::Mesh;
    const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];
    burn_tt::attach(burn_tt::TtDevice::new(0), |serve| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let mut s = Session::open(
                    Device::open(t).unwrap(),
                    tt_firmware_images::ROLES,
                    TileChoice::Count(12),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions = sessions.try_into().ok().unwrap();
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1)
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine =
            TpEngine::new(mesh, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 1 << 40, 1024)?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}
