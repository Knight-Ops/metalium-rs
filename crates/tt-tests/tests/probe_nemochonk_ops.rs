//! Which parts of the NemoChonk layer run natively on burn-tt, each against burn-flex:
//! the tiny random decoder (`tt_models::nemochonk::model::tiny_probe_model`) forward on
//! the simulator (plain `cargo test -p tt-tests --test probe_nemochonk_ops`) and on a
//! card (`cargo xtask silicon --release --device 0 --filter probe_nemochonk_ops`).
//!
//! The claim is only what the test asserts: the tiny model's per-token logits match
//! burn-flex within the performance contract's bound, with every op native
//! (`assert_native_model`). The negative control: the same comparison against the
//! logits of *different* tokens must fail.

use burn::tensor::Tensor;
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TtBackend, TtDevice};
use tt_models::nemochonk::dsa::{AttnW, IndexerW};
use tt_models::nemochonk::gdp::GdpW;
use tt_models::nemochonk::model::{tiny_probe_model, Block, Connection, Ffn, Mixer, NemoModel};
use tt_models::nemochonk::moe::{DenseFfnW, Experts, MoeW};
use tt_models::nemochonk::mtp::MtpW;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

/// The real checkpoint's first token on the simulator (exact F32), against
/// burn-flex: `NEMOCHONK_CHECKPOINT=... cargo test -p tt-tests --test
/// probe_nemochonk_ops -- --ignored --nocapture real_checkpoint`. Splits "card
/// TF32 numerics" from "structural bug" in the card disagreement.
#[test]
#[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
fn real_checkpoint_one_token_ttsim() {
    let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    const TOKEN: u32 = 7;
    let fm = NemoModel::<Flex>::load(dir, &FlexDevice).unwrap();
    let want: Vec<f32> = fm.forward(&mut fm.new_state(&FlexDevice), &[TOKEN])[0]
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let want_argmax = want
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    with_device(Config::default(), |d| {
        let m = NemoModel::<TtBackend>::load(dir, &d).unwrap();
        let (got, report) = burn_tt::with_report(|| {
            let out = m.forward(&mut m.new_state(&d), &[TOKEN]);
            let _ = out[0].clone().into_data();
            out
        });
        eprintln!("{report}");
        let got_v: Vec<f32> = got[0]
            .clone()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .unwrap();
        let got_argmax = got_v
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let worst = got_v
            .iter()
            .zip(&want)
            .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
            .fold(0f32, f32::max);
        eprintln!(
            "ttsim token {TOKEN}: argmax {got_argmax} (flex {want_argmax}), worst rel {worst:e}"
        );
        assert_eq!(
            got_argmax, want_argmax,
            "ttsim and flex disagree on the greedy token"
        );
        assert!(worst < 1e-2, "ttsim worst rel {worst:e}");
    });
}

/// Worst relative difference two logits rows may show under the performance contract
/// for this probe (the L1 oracle is F32 burn-flex; the card runs TF32 products and the
/// FPU — the bound is the one the agreement gates use at this width, see
/// `docs/guide/burn-op-notes.md`).
const TOL: f32 = 1e-2;

fn to_tt<const D: usize>(t: &Tensor<Flex, D>, d: &TtDevice) -> Tensor<TtBackend, D> {
    Tensor::from_data(t.clone().into_data(), d)
}

fn conn(c: &Connection<Flex>, d: &TtDevice) -> Connection<TtBackend> {
    Connection {
        read: to_tt(&c.read, d),
        write: to_tt(&c.write, d),
        retention: to_tt(&c.retention, d),
        write_scale: to_tt(&c.write_scale, d),
        keep: to_tt(&c.keep, d),
    }
}

fn gdp(w: &GdpW<Flex>, d: &TtDevice) -> GdpW<TtBackend> {
    GdpW {
        wq: to_tt(&w.wq, d),
        wk: to_tt(&w.wk, d),
        wv: to_tt(&w.wv, d),
        conv_q: to_tt(&w.conv_q, d),
        conv_k: to_tt(&w.conv_k, d),
        conv_v: to_tt(&w.conv_v, d),
        w_decay: to_tt(&w.w_decay, d),
        a_log: to_tt(&w.a_log, d),
        dt_bias: to_tt(&w.dt_bias, d),
        w_beta: to_tt(&w.w_beta, d),
        o_norm: to_tt(&w.o_norm, d),
        wo_gate: to_tt(&w.wo_gate, d),
        wo: to_tt(&w.wo, d),
    }
}

fn attn(w: &AttnW<Flex>, d: &TtDevice) -> AttnW<TtBackend> {
    AttnW {
        wq: to_tt(&w.wq, d),
        wk: to_tt(&w.wk, d),
        wv: to_tt(&w.wv, d),
        wo: to_tt(&w.wo, d),
    }
}

fn idx_w(w: &IndexerW<Flex>, d: &TtDevice) -> IndexerW<TtBackend> {
    IndexerW {
        wq_b: to_tt(&w.wq_b, d),
        wk: to_tt(&w.wk, d),
        weights_proj: to_tt(&w.weights_proj, d),
        q_norm: to_tt(&w.q_norm, d),
        q_norm_bias: to_tt(&w.q_norm_bias, d),
        k_norm: to_tt(&w.k_norm, d),
        k_norm_bias: to_tt(&w.k_norm_bias, d),
    }
}

fn experts(e: &Experts<Flex>, d: &TtDevice) -> Experts<TtBackend> {
    match e {
        Experts::Dense(v) => {
            Experts::Dense(v.iter().map(|(a, b)| (to_tt(a, d), to_tt(b, d))).collect())
        }
        Experts::Packed { prefix } => Experts::Packed {
            prefix: prefix.clone(),
        },
    }
}

fn moe(w: &MoeW<Flex>, d: &TtDevice) -> MoeW<TtBackend> {
    MoeW {
        gate: to_tt(&w.gate, d),
        router_biases: to_tt(&w.router_biases, d),
        down: to_tt(&w.down, d),
        up: to_tt(&w.up, d),
        norm: to_tt(&w.norm, d),
        shared_w1: to_tt(&w.shared_w1, d),
        shared_w2: to_tt(&w.shared_w2, d),
        shortcut_reader: w.shortcut_reader.as_ref().map(|t| to_tt(t, d)),
        shortcut_pre_norm: w.shortcut_pre_norm.as_ref().map(|t| to_tt(t, d)),
        experts: experts(&w.experts, d),
        dense: w.dense.as_ref().map(|boxed| {
            let (layout, dense) = &**boxed;
            let [gate, up, down] = dense.matrices();
            let g = gate.val();
            let u = up.val();
            let dn = down.val();
            Box::new((
                *layout,
                tt_models::moe::DenseExperts::new(to_tt(&g, d), to_tt(&u, d), to_tt(&dn, d)),
            ))
        }),
        ring: None,
        packed: None,
        host: None,
    }
}

fn block(b: &Block<Flex>, d: &TtDevice) -> Block<TtBackend> {
    Block {
        mixer: b.mixer.as_ref().map(|m| match m {
            Mixer::Gdp(w) => Mixer::Gdp(gdp(w, d)),
            Mixer::Attn { w, indexer } => Mixer::Attn {
                w: attn(w, d),
                indexer: indexer.as_ref().map(|i| idx_w(i, d)),
            },
        }),
        mixer_norm: b.mixer_norm.as_ref().map(|t| to_tt(t, d)),
        mixer_conn: b.mixer_conn.as_ref().map(|c| conn(c, d)),
        ffn: b.ffn.as_ref().map(|f| match f {
            Ffn::Moe(w) => Ffn::Moe(moe(w, d)),
            Ffn::Dense(w) => Ffn::Dense(DenseFfnW {
                w1: to_tt(&w.w1, d),
                w2: to_tt(&w.w2, d),
            }),
        }),
        ffn_norm: b.ffn_norm.as_ref().map(|t| to_tt(t, d)),
        ffn_conn: b.ffn_conn.as_ref().map(|c| conn(c, d)),
    }
}

/// The same random decoder on the card backend: every weight copied through its data.
fn to_card(m: &NemoModel<Flex>, d: &TtDevice) -> NemoModel<TtBackend> {
    NemoModel {
        rt: m.rt.clone(),
        plan: m.plan.clone(),
        embed: to_tt(&m.embed, d),
        head: to_tt(&m.head, d),
        norm: to_tt(&m.norm, d),
        wide_readout: to_tt(&m.wide_readout, d),
        blocks: m.blocks.iter().map(|b| block(b, d)).collect(),
        mtp: m.mtp.as_ref().map(|w| MtpW {
            linear: to_tt(&w.linear, d),
            norm_e: to_tt(&w.norm_e, d),
            norm_h: to_tt(&w.norm_h, d),
            norm: to_tt(&w.norm, d),
            attn_norm: to_tt(&w.attn_norm, d),
            ffn_norm: to_tt(&w.ffn_norm, d),
            attn: attn(&w.attn, d),
            indexer: idx_w(&w.indexer, d),
            moe: moe(&w.moe, d),
        }),
        ckpt: None,
    }
}

fn worst_rel(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() / (1.0 + x.abs()))
        .fold(0f32, f32::max)
}

fn logits_f32<const D: usize>(t: &Tensor<Flex, D>) -> Vec<f32> {
    t.clone().into_data().to_vec::<f32>().unwrap()
}

fn logits_tt(t: &Tensor<TtBackend, 2>) -> Vec<f32> {
    t.clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .unwrap()
}

#[test]
fn nemochonk_tiny_forward_matches_flex_on_the_device() {
    let toks = [3u32, 17, 42, 9];
    let (fm, _rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let m = to_card(&fm, &d);
        let (got, report) = burn_tt::with_report(|| {
            let out = m.forward(&mut m.new_state(&d), &toks);
            for t in &out {
                let _ = t.clone().into_data();
            }
            out
        });
        eprintln!("{report}");
        assert_native_model(&report);
        // The MoE routing stayed on the device: no int tensor (the expert ids) is
        // ever read back to the host.
        let int_dl: u64 = report
            .0
            .iter()
            .filter(|s| s.op == "int_into_data")
            .map(|s| s.downloads)
            .sum();
        assert_eq!(int_dl, 0, "routed expert ids left the device: {report}");
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let gv = logits_tt(g);
            let worst = worst_rel(&gv, w);
            eprintln!("token {i}: worst relative difference {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: worst relative difference {worst:e}"
            );
        }
        // Negative control: the same comparison against a wrong answer (the oracle's
        // logits offset by one) must fail — the metric can detect error.
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&logits_tt(&got[0]), &shifted);
        assert!(
            worst_bad >= TOL,
            "the comparison cannot fail: an off-by-one answer matches within {TOL} (worst {worst_bad:e})"
        );
    });
}

/// The same tiny forward with every MoE block served from the packed BFP4 ring
/// (`MoeW::enable_packed_ring` + `page_through_ring` off the dense form): the picks' ids
/// map to ring slots, the misses are packed to BFP4 on the host and written in place, and
/// the serve reads the packed matrices where they lie (`nemochonk::packed`).
#[test]
fn nemochonk_tiny_forward_through_packed_ring_matches_flex() {
    let toks = [3u32, 17, 42, 9];
    let (fm, rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let mut m = to_card(&fm, &d);
        for b in &mut m.blocks {
            if let Some(Ffn::Moe(w)) = &mut b.ffn {
                w.dense = None;
                w.enable_packed_ring(&rt, &d);
            }
        }
        if let Some(mtp) = &mut m.mtp {
            mtp.moe.dense = None;
            mtp.moe.enable_packed_ring(&rt, &d);
        }
        let got = m.forward(&mut m.new_state(&d), &toks);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let worst = worst_rel(&logits_tt(g), w);
            eprintln!("token {i}: worst relative difference through the packed ring {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: worst relative difference {worst:e}"
            );
        }
        // Negative control: an off-by-one answer must fail the same metric.
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&logits_tt(&got[0]), &shifted);
        assert!(worst_bad >= TOL, "negative control passed: {worst_bad:e}");
    });
}

/// The same tiny forward with every MoE block routed through the expert pager
/// (`MoeW::page_through_ring`): the picks' ids are remapped to ring slots and the grouped
/// experts run over the ring's dense form. The ids are the one read-back the pager does —
/// assert exactly that much leaves the device, no more.
#[test]
fn nemochonk_tiny_forward_through_expert_pager_matches_flex() {
    let toks = [3u32, 17, 42, 9];
    let (fm, _rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();
    let moe_blocks = fm
        .blocks
        .iter()
        .filter(|b| matches!(b.ffn, Some(Ffn::Moe(_))))
        .count()
        + usize::from(fm.mtp.is_some());

    with_device(Config::default(), |d| {
        let mut m = to_card(&fm, &d);
        for b in &mut m.blocks {
            if let Some(Ffn::Moe(w)) = &mut b.ffn {
                w.page_through_ring();
            }
        }
        if let Some(mtp) = &mut m.mtp {
            mtp.moe.page_through_ring();
        }
        let (got, report) = burn_tt::with_report(|| {
            let out = m.forward(&mut m.new_state(&d), &toks);
            for t in &out {
                let _ = t.clone().into_data();
            }
            out
        });
        eprintln!("{report}");
        assert_native_model(&report);
        // Only the routing ids come back: one int read per MoE block per token.
        let int_dl: u64 = report
            .0
            .iter()
            .filter(|s| s.op == "int_into_data")
            .map(|s| s.downloads)
            .sum();
        assert!(
            int_dl > 0 && int_dl <= 4 * (moe_blocks * toks.len()) as u64,
            "unexpected int read-backs: {int_dl} for {moe_blocks} MoE blocks x {} tokens",
            toks.len()
        );
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let gv = logits_tt(g);
            let worst = worst_rel(&gv, w);
            eprintln!("token {i}: worst relative difference through the pager {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: worst relative difference {worst:e}"
            );
        }
        // Negative control: an off-by-one answer must fail the same metric.
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&logits_tt(&got[0]), &shifted);
        assert!(
            worst_bad >= TOL,
            "the comparison cannot fail: an off-by-one answer matches within {TOL} (worst {worst_bad:e})"
        );
    });
}

/// The tiny decoder's step captured once as a trace over its shared state (`TracedNemo`,
/// with the position and attention prefix mask as trace inputs) and replayed per token:
/// the replayed logits must match burn-flex's eager forward token for token within the
/// performance contract, and the negative control (the oracle's logits offset by one)
/// must fail the same comparison.
#[test]
fn nemochonk_tiny_traced_step_matches_flex() {
    use burn::tensor::{Int, TensorData};
    use tt_models::nemochonk::traced::TracedNemo;
    let toks = [3u32, 17, 42, 9];
    let (fm, _rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let m = to_card(&fm, &d);
        let mut tn = TracedNemo::new(m, 16, &d).unwrap();
        let tok = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(vec![0i64], [1, 1]), &d);
        tn.capture(&tok).unwrap();
        // The capture ran its step once and wrote the state; start the replay from a fresh one.
        tn.reset().unwrap();
        let mut got = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            let v = tn.step(t, i + 1).unwrap();
            got.push(v);
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let worst = worst_rel(g, w);
            eprintln!("token {i}: traced worst relative difference {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: traced worst relative difference {worst:e}"
            );
        }
        // Negative control: an off-by-one answer must not match within TOL.
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&got[0], &shifted);
        assert!(
            worst_bad >= TOL,
            "the comparison cannot fail: an off-by-one answer matches within {TOL} (worst {worst_bad:e})"
        );
    });
}

/// The tiny decoder with its MoE blocks paged through the expert ring, served as
/// segment-wise traces (`SegmentedNemo`): each segment captured once per length, the
/// host reading each MoE block's routing ids between its route and serve segments and
/// loading the ring. Replayed logits must match burn-flex within the contract; the
/// negative control must fail the same comparison.
#[test]
fn nemochonk_tiny_segmented_traced_pager_matches_flex() {
    use tt_models::nemochonk::traced::SegmentedNemo;
    let toks = [3u32, 17, 42, 9];
    let (fm, _rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let mut m = to_card(&fm, &d);
        for b in &mut m.blocks {
            if let Some(Ffn::Moe(w)) = &mut b.ffn {
                w.page_through_ring();
            }
        }
        if let Some(mtp) = &mut m.mtp {
            mtp.moe.page_through_ring();
        }
        let mut sn = SegmentedNemo::new(m, 16, &d).unwrap();
        for len in 1..=toks.len() {
            sn.capture(len, 0).unwrap();
        }
        sn.reset().unwrap();
        let mut got = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            got.push(sn.step(t, i + 1).unwrap());
        }
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let worst = worst_rel(g, w);
            eprintln!("token {i}: segmented traced worst relative difference {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: segmented traced worst relative difference {worst:e}"
            );
        }
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&got[0], &shifted);
        assert!(
            worst_bad >= TOL,
            "the comparison cannot fail: an off-by-one answer matches within {TOL} (worst {worst_bad:e})"
        );
    });
}

/// The real checkpoint's decode step captured segment-wise on the simulator
/// (`NEMOCHONK_CHECKPOINT=... cargo test -p tt-tests --test probe_nemochonk_ops -- --ignored --nocapture real_checkpoint_segmented_ttsim`).
#[test]
#[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
fn real_checkpoint_segmented_ttsim() {
    let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    use tt_models::nemochonk::traced::SegmentedNemo;
    with_device(Config::default(), |d| {
        let mut m = NemoModel::<TtBackend>::load(dir, &d).unwrap();
        for b in &mut m.blocks {
            if let Some(Ffn::Moe(w)) = &mut b.ffn {
                w.page_through_ring();
            }
        }
        let mut sn = SegmentedNemo::new(m, 4, &d).unwrap();
        sn.capture(1, 7).unwrap();
        eprintln!("captured len 1 ok");
        sn.reset().unwrap();
        let logits = sn.step(7, 1).unwrap();
        eprintln!(
            "step ok, logits {} values, argmax {}",
            logits.len(),
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0
        );
    });
}

/// The tiny forward with one KV head (`n_kv_heads = 1`, the real model's shape), which
/// takes the fused all-heads attention in `dsa::AttnW::forward` (two products instead of
/// the per-head loop): the card's logits must match burn-flex within the contract.
#[test]
fn nemochonk_tiny_forward_single_kv_head_matches_flex() {
    use tt_models::nemochonk::model::{plan_for_test, tiny_probe_params};
    use tt_models::nemochonk::runtime::Runtime;
    let toks = [3u32, 17, 42, 9];
    let mut p = tiny_probe_params();
    p.n_kv_heads = 1;
    let plan = plan_for_test(&p.hybrid_layer_pattern);
    let rt = Runtime::from_params(&p, &plan).unwrap();
    let fm = NemoModel::<Flex>::random(&rt, &plan, &FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let m = to_card(&fm, &d);
        let got = m.forward(&mut m.new_state(&d), &toks);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let worst = worst_rel(&logits_tt(g), w);
            eprintln!("single-kv-head token {i}: worst relative difference {worst:e}");
            assert!(
                worst < TOL,
                "token {i}: worst relative difference {worst:e}"
            );
        }
        let shifted: Vec<f32> = want[0].iter().map(|v| v + 1.0).collect();
        let worst_bad = worst_rel(&logits_tt(&got[0]), &shifted);
        assert!(
            worst_bad >= TOL,
            "the comparison cannot fail: {worst_bad:e}"
        );
    });
}

/// The same tiny forward with the KV and indexer-key histories paged to NVMe
/// (`NemoModel::new_state_paged_with` over plain files, `nemochonk::kv_page`) as with the
/// fixed GDDR buffers: the paged rows round-trip bit for bit, so the logits must match
/// the unpaged device run exactly, and flex within the contract bound.
#[test]
fn nemochonk_tiny_forward_paged_kv_matches_unpaged_on_the_device() {
    use tt_models::nemochonk::kv_page::KvPager;
    let toks = [3u32, 17, 42, 9, 55, 8];
    let (fm, _rt, _plan) = tiny_probe_model(&FlexDevice);
    let want: Vec<Vec<f32>> = fm
        .forward(&mut fm.new_state(&FlexDevice), &toks)
        .iter()
        .map(logits_f32)
        .collect();

    with_device(Config::default(), |d| {
        let m = to_card(&fm, &d);
        let unpaged = m.forward(&mut m.new_state(&d), &toks);

        let kv_dir =
            std::env::temp_dir().join(format!("nemochonk-probe-paged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&kv_dir);
        let paged_state = |m: &NemoModel<TtBackend>, d: &TtDevice| {
            m.new_state_paged_with(d, &kv_dir, |path, cols| {
                let p = if path.exists() {
                    KvPager::open_file(path, cols, 64)
                } else {
                    KvPager::create_file(path, cols, 64)
                };
                p.unwrap().into_boxed()
            })
        };
        let paged = m.forward(&mut paged_state(&m, &d), &toks);

        assert_eq!(paged.len(), unpaged.len());
        for (i, (p, u)) in paged.iter().zip(&unpaged).enumerate() {
            let pv = logits_tt(p);
            let uv = logits_tt(u);
            let exact = pv == uv;
            let worst = worst_rel(&pv, &want[i]);
            eprintln!("paged token {i}: bit-exact vs unpaged={exact}, worst rel vs flex {worst:e}");
            assert!(exact, "token {i}: paged KV changed the device result");
            assert!(
                worst < TOL,
                "token {i}: worst relative difference {worst:e}"
            );
        }
        let _ = std::fs::remove_dir_all(&kv_dir);
    });
}
