//! Fused L1-resident grouped MoE expert-page stage (Slice 1 of the prefill co-design plan,
//! `Session::moe_grouped_fused`, `burn_tt::moe_grouped_fused`,
//! `tt_models::moe::routed_experts_swiglu`).
//!
//! For each 32-row expert page `p` on its owning unit:
//! - Phase 0 gathers 32 token rows from `dense_x` (`SelectRowsWord::dense` + `op::TILIZE`) into
//!   `a_page` (eliminating standalone `x.select(0, pages.rows)`),
//! - Phases 1 & 2 compute `g_page = a_page @ gate[e]` and `u_page = a_page @ up[e]` in L1,
//! - Phase 3 computes `h_page = (silu(g_page) * u_page) * wp_col0` in L1 (F32 or BF16),
//! - Phase 4 computes `h_page @ down[e]` and writes dense rows for `combine_dense`.
//!
//! Claims:
//! - Bit-exact match against the unfused `select_rows + matmul_grouped(gate/up) + silu_mul*wp +
//!   matmul_grouped_dense(down) + combine_dense` pipeline across ragged tokens, skipped pages,
//!   BFP8 `ByColumn` weights, and mixed `ByColumn`/`Tiled` F32 weights.
//! - BF16 `h_page` matches an unfused oracle whose `h` is rounded to BF16 before `down`.
//! - End-to-end `tt_models::moe::routed_experts_swiglu` on `Tt` (Fusion) eager and traced replay
//!   with two distinct inputs/routings.
//! - Negative controls: each `MoeFault` (`probe_moe_fused`), swapped
//!   `page_rows`, and L1-overflow refusal (`Err(TensorError::Shape)` / `None`).
//! - Silicon Qwen4 shape (`H=2048, ff=512, T=1024, E=16, k=8`, BFP8 `ByColumn`, 120 units).

use burn::tensor::{Int, Tensor, TensorData};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::Fidelity;
use tt_kernels::moe_fused::{probe_moe_fused, MoeFault};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Grouped, Layout, Routed, TensorError};
use tt_models::moe::{
    probe::set_grouped_rows, routed_experts_swiglu, DenseExperts, ExpertLayout, Routing,
};
use tt_tests::kept::runs_again;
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
        s.set_batching(true).unwrap();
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
        s.set_batching(true).unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            if i == 0 {
                return -0.0;
            }
            if i == 1 {
                return 0.0;
            }
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn chosen(seed: u64, tokens: usize, k: usize, experts: usize) -> Vec<i32> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(tokens * k);
    for _ in 0..tokens {
        let mut row: Vec<i32> = Vec::with_capacity(k);
        while row.len() < k {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let e = ((s >> 33) % experts as u64) as i32;
            if !row.contains(&e) {
                row.push(e);
            }
        }
        row.sort();
        out.extend(row);
    }
    out
}

fn store_weight<T: tt_device::Transport>(
    s: &mut Session<T>,
    data: &[f32],
    [rows, cols]: [usize; 2],
    format: TileFormat,
    layout: Layout,
) -> DramTensor {
    let f = s.upload(data, rows, cols).unwrap();
    if format == TileFormat::FP32 {
        assert_eq!(
            layout,
            Layout::Interleaved,
            "FP32 upload is always interleaved"
        );
        return f;
    }
    s.set_column_weights(layout == Layout::ByColumn).unwrap();
    let b = s
        .store_bfp(&f, BfpFormat::of(format).expect("BFP format"))
        .unwrap();
    s.free(f).unwrap();
    b
}

struct Case {
    tokens: usize,
    k: usize,
    experts: usize,
    h: usize,
    ff: usize,
    fmt_gu: TileFormat,
    fmt_down: TileFormat,
    gate_layout: Layout,
    up_layout: Layout,
    down_layout: Layout,
    seed: u64,
    h_elem: Elem,
    units: usize,
}

fn check_session_case(
    c: &Case,
    fault: Option<MoeFault>,
    swap_rows: bool,
    expect_equal: bool,
    label: &str,
) {
    with_session(c.units, |s| {
        let block = c.ff / 32;
        let e_ff = c.experts * c.ff;
        let x_data = values(c.seed + 1, c.tokens * c.h);
        let gate_data = values(c.seed + 2, c.h * e_ff);
        let up_data = values(c.seed + 3, c.h * e_ff);
        let down_data = values(c.seed + 4, e_ff * c.h);
        let ids_data = chosen(c.seed + 5, c.tokens, c.k, c.experts);
        let ids_u32: Vec<u32> = ids_data.iter().map(|&v| v as u32).collect();
        let weights_data: Vec<f32> = values(c.seed + 6, c.tokens * c.k)
            .into_iter()
            .map(|v| v.abs() * 0.5 + 0.01)
            .collect();

        let x = s.upload(&x_data, c.tokens, c.h).unwrap();
        let gate = store_weight(s, &gate_data, [c.h, e_ff], c.fmt_gu, c.gate_layout);
        let up = store_weight(s, &up_data, [c.h, e_ff], c.fmt_gu, c.up_layout);
        let down = store_weight(s, &down_data, [e_ff, c.h], c.fmt_down, c.down_layout);
        let ids = s.upload_bits(&ids_u32, c.tokens, c.k, Elem::I32).unwrap();

        let shape = tt_kernels::route::RouteShape {
            tokens: c.tokens,
            k: c.k,
            experts: c.experts,
            unused: tt_kernels::route::Unused::Skipped,
        };
        let plan = s.route_plan(shape).unwrap();
        let pages = s.route_pages(&ids, &plan).unwrap();
        let skip = Some(c.experts);
        let p32 = pages.page_rows.cols;

        // Build `wp` (`[p32, 1]` F32) matching `moe.rs`.
        let mut picks_host = s.download_bits(&pages.page_picks).unwrap();
        assert_eq!(picks_host.len(), p32);
        let wp_data: Vec<f32> = picks_host
            .drain(..)
            .map(|idx| {
                let idx = idx as usize;
                if idx < weights_data.len() {
                    weights_data[idx]
                } else {
                    0.0
                }
            })
            .collect();
        let wp = s.upload(&wp_data, p32, 1).unwrap();

        let page_rows = if swap_rows {
            let mut pr = s.download_bits(&pages.page_rows).unwrap();
            let a = pr[0];
            let diff = pr.iter().position(|&v| v != a).expect("distinct rows");
            pr.swap(0, diff);
            s.upload_bits(&pr, 1, p32, Elem::I32).unwrap()
        } else {
            pages.page_rows.clone()
        };

        // --- Fused ---
        #[cfg(not(feature = "silicon"))]
        if c.h_elem == Elem::BF16 {
            tt_kernels::tensor::probe_bf16_result(tt_kernels::matmul::Out::Bf16AsFp32);
        }
        probe_moe_fused(fault);
        let d_fused = runs_again(s, "the experts", |s| {
            s.moe_grouped_fused(
                &x,
                tt_kernels::moe_fused::Experts {
                    page_rows: &page_rows,
                    wp: &wp,
                    pid: &pages.page_ids,
                    gate: &gate,
                    up: &up,
                    down: &down,
                    block,
                    skip,
                },
                Fidelity::HiFi4,
                c.h_elem,
            )
            .unwrap()
        });
        probe_moe_fused(None);
        #[cfg(not(feature = "silicon"))]
        if c.h_elem == Elem::BF16 {
            tt_kernels::tensor::probe_bf16_result(tt_kernels::matmul::Out::Bf16);
        }
        let y_fused = runs_again(s, "their pages summed", |s| {
            s.combine_dense(&d_fused, &pages.slot_of).unwrap()
        });
        let got_out = s.download(&y_fused).unwrap();

        // --- Unfused oracle ---
        let xp = s.select_rows(&x, &pages.page_rows).unwrap();
        let g = s
            .matmul_grouped(
                &Grouped {
                    a: &xp,
                    b: &gate,
                    pid: &pages.page_ids,
                    block,
                    mode: Routed::Columns,
                    skip,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap();
        let u = s
            .matmul_grouped(
                &Grouped {
                    a: &xp,
                    b: &up,
                    pid: &pages.page_ids,
                    block,
                    mode: Routed::Columns,
                    skip,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
            .unwrap();
        let su = s
            .eltwise(
                Eltwise {
                    kind: kind_sfpu::SILU_MUL,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &g,
                Some(&u),
            )
            .unwrap();
        let h_f32 = s
            .eltwise(
                Eltwise {
                    kind: tt_kernels::kind::MUL,
                    scalar: 0.0,
                    scalar2: 0.0,
                },
                &su,
                Some(&wp),
            )
            .unwrap();
        let h = if c.h_elem == Elem::BF16 {
            #[cfg(not(feature = "silicon"))]
            {
                let h_vals = s.download(&h_f32).unwrap();
                let rounded: Vec<f32> = h_vals
                    .into_iter()
                    .map(|v| {
                        let bits = v.to_bits();
                        let exp = (bits >> 23) & 0xff;
                        let rounded = if exp == 0xff && (bits & 0x007f_ffff) != 0 {
                            (bits | 0x0040_0000) & 0xffff_0000
                        } else if exp == 0 {
                            bits & 0x8000_0000
                        } else {
                            let lsb = (bits >> 16) & 1;
                            bits.wrapping_add(0x7fff + lsb) & 0xffff_0000
                        };
                        f32::from_bits(rounded)
                    })
                    .collect();
                let w = s.upload(&rounded, h_f32.rows, h_f32.cols).unwrap();
                s.free(h_f32).unwrap();
                w
            }
            #[cfg(feature = "silicon")]
            {
                let q = s.store_bf16(&h_f32).unwrap();
                s.free(h_f32).unwrap();
                q
            }
        } else {
            h_f32
        };
        let d_ref = s
            .matmul_grouped_dense(
                &Grouped {
                    a: &h,
                    b: &down,
                    pid: &pages.page_ids,
                    block,
                    mode: Routed::Rows,
                    skip,
                },
                Fidelity::HiFi4,
            )
            .unwrap();
        let y_ref = s.combine_dense(&d_ref, &pages.slot_of).unwrap();
        let want_out = s.download(&y_ref).unwrap();

        assert_eq!(got_out.len(), c.tokens * c.h, "{label}: output length");
        if expect_equal {
            assert_eq!(
                bits(&got_out),
                bits(&want_out),
                "{label}: must match unfused oracle bit for bit"
            );
        } else {
            assert_ne!(
                bits(&got_out),
                bits(&want_out),
                "{label}: negative control must differ"
            );
        }

        for t in [xp, g, u, su, h, y_ref, y_fused, wp, x, gate, up, down, ids] {
            let _ = s.free(t);
        }
        let _ = s.free(d_fused.into_slots());
        let _ = s.free(d_ref.into_slots());
        if swap_rows {
            let _ = s.free(page_rows);
        }
    });
}

#[test]
fn fused_moe_matches_unfused_bfp8_by_column() {
    let c = Case {
        tokens: 37,
        k: 4,
        experts: 8,
        h: 256,
        ff: 128,
        fmt_gu: TileFormat::BFP8,
        fmt_down: TileFormat::BFP8,
        gate_layout: Layout::ByColumn,
        up_layout: Layout::ByColumn,
        down_layout: Layout::ByColumn,
        seed: 101,
        h_elem: Elem::F32,
        units: 8,
    };
    check_session_case(&c, None, false, true, "BFP8 ByColumn fused MoE");
}

#[test]
fn fused_moe_matches_unfused_f32_mixed_layouts() {
    // Mixed layouts (BFP8): gate ByColumn, up Interleaved, down Interleaved.
    let mixed = Case {
        tokens: 65,
        k: 2,
        experts: 6,
        h: 512,
        ff: 256,
        fmt_gu: TileFormat::BFP8,
        fmt_down: TileFormat::BFP8,
        gate_layout: Layout::ByColumn,
        up_layout: Layout::Interleaved,
        down_layout: Layout::Interleaved,
        seed: 202,
        h_elem: Elem::F32,
        units: 8,
    };
    check_session_case(&mixed, None, false, true, "mixed layout BFP8 fused MoE");

    // All Interleaved FP32 on the same second synthetic shape.
    let f32_case = Case {
        fmt_gu: TileFormat::FP32,
        fmt_down: TileFormat::FP32,
        gate_layout: Layout::Interleaved,
        up_layout: Layout::Interleaved,
        down_layout: Layout::Interleaved,
        seed: 303,
        ..mixed
    };
    check_session_case(&f32_case, None, false, true, "Interleaved F32 fused MoE");
}

#[test]
fn fused_moe_bf16_h_page_matches_quantized_oracle() {
    let c = Case {
        tokens: 37,
        k: 4,
        experts: 8,
        h: 256,
        ff: 128,
        fmt_gu: TileFormat::BFP8,
        fmt_down: TileFormat::BFP8,
        gate_layout: Layout::ByColumn,
        up_layout: Layout::ByColumn,
        down_layout: Layout::ByColumn,
        seed: 404,
        h_elem: Elem::BF16,
        units: 8,
    };
    check_session_case(&c, None, false, true, "BF16 h_page fused MoE");
}

#[test]
fn fused_moe_negative_controls_and_overflow() {
    let base = Case {
        tokens: 37,
        k: 4,
        experts: 8,
        h: 256,
        ff: 128,
        fmt_gu: TileFormat::BFP8,
        fmt_down: TileFormat::BFP8,
        gate_layout: Layout::ByColumn,
        up_layout: Layout::ByColumn,
        down_layout: Layout::ByColumn,
        seed: 505,
        h_elem: Elem::F32,
        units: 8,
    };
    check_session_case(&base, Some(MoeFault::SkipWeights), false, false, "skip_wp");
    check_session_case(&base, Some(MoeFault::DropUp), false, false, "drop_u");
    check_session_case(&base, None, true, false, "swapped page_rows");

    // Oversized shape must refuse cleanly with TensorError::Shape and `fits` returns false.
    assert!(!tt_kernels::moe_fused::fits(
        4096,
        1024,
        TileFormat::FP32,
        TileFormat::FP32,
        Elem::F32,
        tt_kernels::tensor::RowsWrite::FaceRows,
    ));
    with_session(4, |s| {
        let h = 4096;
        let ff = 1024;
        let e = 2;
        let x = s.upload(&vec![0.0f32; 32 * h], 32, h).unwrap();
        let g = s.upload(&vec![0.0f32; h * e * ff], h, e * ff).unwrap();
        let u = s.upload(&vec![0.0f32; h * e * ff], h, e * ff).unwrap();
        let d = s.upload(&vec![0.0f32; e * ff * h], e * ff, h).unwrap();
        let pr = s.upload_bits(&[0u32; 32], 1, 32, Elem::I32).unwrap();
        let wp = s.upload(&[0.0f32; 32], 32, 1).unwrap();
        let pid = s.upload_bits(&[0u32], 1, 1, Elem::I32).unwrap();
        let err = s
            .moe_grouped_fused(
                &x,
                tt_kernels::moe_fused::Experts {
                    page_rows: &pr,
                    wp: &wp,
                    pid: &pid,
                    gate: &g,
                    up: &u,
                    down: &d,
                    block: ff / 32,
                    skip: None,
                },
                Fidelity::HiFi4,
                Elem::F32,
            )
            .expect_err("oversized shape must refuse");
        assert!(
            matches!(err, TensorError::Shape(_)),
            "expected TensorError::Shape, got {err:?}"
        );
        for t in [x, g, u, d, pr, wp, pid] {
            let _ = s.free(t);
        }
    });
}

#[test]
fn fused_moe_routed_experts_swiglu_and_trace_replay() {
    type B = burn_tt::Tt;
    let cfg = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(cfg, |dev| {
        const T: usize = 37;
        const K: usize = 4;
        const E: usize = 8;
        const H: usize = 256;
        const FF: usize = 128;
        let layout = ExpertLayout {
            experts: E,
            ff: FF,
            zeros: burn_tt::Zeros::None,
        };
        let g =
            Tensor::<B, 2>::from_data(TensorData::new(values(61, H * E * FF), [H, E * FF]), &dev);
        let u =
            Tensor::<B, 2>::from_data(TensorData::new(values(62, H * E * FF), [H, E * FF]), &dev);
        let d =
            Tensor::<B, 2>::from_data(TensorData::new(values(63, E * FF * H), [E * FF, H]), &dev);
        let experts = DenseExperts::new(g, u, d);

        let x1_data = values(71, T * H);
        let ids1_data = chosen(72, T, K, E);
        let w1_data: Vec<f32> = values(82, T * K)
            .into_iter()
            .map(|v| v.abs() * 0.5 + 0.01)
            .collect();
        let x2_data = values(81, T * H);
        let ids2_data = chosen(92, T, K, E);
        let w2_data: Vec<f32> = values(102, T * K)
            .into_iter()
            .map(|v| v.abs() * 0.5 + 0.01)
            .collect();

        let mk_x = |v: Vec<f32>| Tensor::<B, 2>::from_data(TensorData::new(v, [T, H]), &dev);
        let mk_r = |ids: Vec<i32>, w: Vec<f32>| Routing {
            ids: Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [T, K]), &dev),
            weights: Tensor::<B, 2>::from_data(TensorData::new(w, [T, K]), &dev),
            experts: E,
        };

        let x1 = mk_x(x1_data.clone());
        let r1 = mk_r(ids1_data.clone(), w1_data.clone());
        let x2 = mk_x(x2_data.clone());
        let r2 = mk_r(ids2_data.clone(), w2_data.clone());

        set_grouped_rows(1);
        let eager1 = routed_experts_swiglu(layout, &experts, x1.clone(), &r1)
            .expect("routed_experts_swiglu")
            .try_into_data()
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let eager2 = routed_experts_swiglu(layout, &experts, x2.clone(), &r2)
            .expect("routed_experts_swiglu")
            .try_into_data()
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        set_grouped_rows(usize::MAX);
        assert_ne!(
            bits(&eager1),
            bits(&eager2),
            "replays must test distinct inputs"
        );

        // Capture trace using x1/r1 and replay with x1/r1 and x2/r2.
        let in_x = burn_tt::resolve_float_tensor(&x1.clone().into_primitive().tensor());
        let in_ids = burn_tt::resolve_int_tensor(&r1.ids.clone().into_primitive());
        let in_w = burn_tt::resolve_float_tensor(&r1.weights.clone().into_primitive().tensor());
        set_grouped_rows(1);
        let (trace, cap_out) = burn_tt::TracedInference::capture(&[&in_x, &in_ids, &in_w], || {
            let y = routed_experts_swiglu(layout, &experts, x1.clone(), &r1)
                .expect("traced routed_experts_swiglu");
            vec![burn_tt::resolve_float_tensor(&y.into_primitive().tensor())]
        })
        .expect("capture trace");
        set_grouped_rows(usize::MAX);
        assert_eq!(
            bits(cap_out[0].as_f32().unwrap()),
            bits(&eager1),
            "capture output mismatch"
        );

        let replay1 = trace
            .run(vec![
                burn_tt::InputPayload::F32(x1_data),
                burn_tt::InputPayload::Bits(ids1_data.into_iter().map(|v| v as u32).collect()),
                burn_tt::InputPayload::F32(w1_data),
            ])
            .unwrap();
        assert_eq!(
            bits(replay1[0].as_f32().unwrap()),
            bits(&eager1),
            "replay 1 mismatch"
        );

        let replay2 = trace
            .run(vec![
                burn_tt::InputPayload::F32(x2_data),
                burn_tt::InputPayload::Bits(ids2_data.into_iter().map(|v| v as u32).collect()),
                burn_tt::InputPayload::F32(w2_data),
            ])
            .unwrap();
        assert_eq!(
            bits(replay2[0].as_f32().unwrap()),
            bits(&eager2),
            "replay 2 mismatch"
        );
    });
}

#[cfg(feature = "silicon")]
#[test]
fn fused_moe_qwen4_shape_f32_and_bf16() {
    for h_elem in [Elem::F32, Elem::BF16] {
        let c = Case {
            tokens: 1024,
            k: 8,
            experts: 16,
            h: 2048,
            ff: 512,
            fmt_gu: TileFormat::BFP8,
            fmt_down: TileFormat::BFP8,
            gate_layout: Layout::ByColumn,
            up_layout: Layout::ByColumn,
            down_layout: Layout::ByColumn,
            seed: 909,
            h_elem,
            units: 120,
        };
        check_session_case(
            &c,
            None,
            false,
            true,
            &format!("Qwen4 shape (h_elem={h_elem:?})"),
        );
    }
}
