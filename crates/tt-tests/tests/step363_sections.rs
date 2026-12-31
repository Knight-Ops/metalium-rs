//! The model code's sections (`burn_tt::profile::section`, `TT_SECTIONS=1`): every op a capture
//! records carries the section open when it was queued (`tt_kernels::trace::OpRecord::section`),
//! nested sections joined by `.`, none where none is open; a run `barriers::prune` merges keeps its
//! first op's section and counts the others (`sections_crossed`). On `burn_tt::Tt` a section's ends
//! drain the fusion stream, so the ops fused into one sit inside one section.
//!
//! Negative control: the same capture with sections off names no section.

#[cfg(not(feature = "silicon"))]
use burn::tensor::{Tensor, TensorData, TensorPrimitive};
#[cfg(not(feature = "silicon"))]
use tt_kernels::session::TileChoice;

#[cfg(not(feature = "silicon"))]
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The captured ops of `x * 2` in section `outer`, its product with `x` in `outer.inner`, then
/// `exp` and `+ 1` outside both: each op's (label, section, sections crossed).
#[cfg(not(feature = "silicon"))]
fn captured(d: &burn_tt::TtDevice) -> Vec<(String, String, u32)> {
    type B = burn_tt::TtBackend;
    let float = |x: Tensor<B, 2>| match x.into_primitive() {
        TensorPrimitive::Float(p) => p,
        TensorPrimitive::QFloat(_) => unreachable!("a float tensor"),
    };
    let state = float(Tensor::<B, 2>::zeros([1, 32], d));
    let mut set = burn_tt::SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
    let x = Tensor::<B, 2>::from_data(TensorData::new(values(7, 64 * 64), [64, 64]), d);
    let input = float(x);
    set.capture(1, &[&input], || {
        let x = Tensor::<B, 2>::from_primitive(TensorPrimitive::Float(input.clone()));
        let y = {
            let _outer = burn_tt::profile::section::<B>(d, "outer");
            let a = x.clone().mul_scalar(2.0);
            let _inner = burn_tt::profile::section::<B>(d, "inner");
            a.matmul(x)
        };
        let z = y.exp().add_scalar(1.0);
        let kept =
            Tensor::<B, 2>::from_primitive(TensorPrimitive::Float(state.clone())).add_scalar(0.0);
        (vec![float(z)], vec![float(kept)])
    })
    .unwrap();
    set.get(1)
        .unwrap()
        .ops()
        .unwrap()
        .iter()
        .map(|o| {
            (
                o.label.to_string(),
                o.section.to_string(),
                o.sections_crossed,
            )
        })
        .collect()
}

#[cfg(not(feature = "silicon"))]
#[test]
fn a_capture_charges_each_op_to_the_section_it_was_queued_in() {
    burn_tt::profile::probe_sections(Some(true));
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        // The negative control first: sections off name nothing.
        burn_tt::profile::probe_sections(Some(false));
        let off = captured(&d);
        assert!(
            off.iter().all(|(_, s, c)| s.is_empty() && *c == 0),
            "sections off: {off:?}"
        );
        burn_tt::profile::probe_sections(Some(true));
        let ops = captured(&d);
        for o in &ops {
            println!("MEASURE op {o:?}");
        }
        let section_of = |label: &str| {
            ops.iter()
                .find(|(l, ..)| l.split(" + ").any(|p| p == label))
                .map_or_else(
                    || panic!("an op labelled {label}: {ops:?}"),
                    |(_, s, c)| (s.as_str(), *c),
                )
        };
        // Each op's own section, or the first of a merged run's, with the crossing counted.
        let (s, c) = section_of("float_mul_scalar");
        assert_eq!(s, "outer", "{ops:?}");
        let (s, c2) = section_of("float_matmul");
        assert!(
            s == "outer.inner" || (s == "outer" && c2 > 0),
            "the product in outer.inner: {ops:?}"
        );
        let (s, c3) = section_of("float_exp");
        assert!(s.is_empty() || c3 > 0, "exp outside every section: {ops:?}");
        let crossings: u32 = ops.iter().map(|(.., c)| c).sum();
        let named: std::collections::BTreeSet<&str> =
            ops.iter().map(|(_, s, _)| s.as_str()).collect();
        assert!(
            named
                .iter()
                .all(|s| ["", "outer", "outer.inner"].contains(s)),
            "only the sections opened: {named:?}"
        );
        println!("MEASURE crossings {crossings} ({c}, {c2}, {c3})");
        // On the fusion stream: the model's own path (eager, the fusion thread queueing the
        // jobs) runs and its sections' drains leave the result as `TtBackend`'s.
        let host = values(9, 64 * 64);
        let run = |dev: &burn_tt::TtDevice| {
            let x =
                Tensor::<burn_tt::Tt, 2>::from_data(TensorData::new(host.clone(), [64, 64]), dev);
            let _s = burn_tt::profile::section::<burn_tt::Tt>(dev, "fused");
            let y = (x.clone() * 2.0 + 1.0).exp();
            drop(_s);
            y.matmul(x).into_data().to_vec::<f32>().unwrap()
        };
        let plain = {
            let x = Tensor::<burn_tt::TtBackend, 2>::from_data(
                TensorData::new(host.clone(), [64, 64]),
                &d,
            );
            let y = (x.clone() * 2.0 + 1.0).exp();
            y.matmul(x).into_data().to_vec::<f32>().unwrap()
        };
        let fused = run(&d);
        assert_eq!(
            fused.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "sections drain the fusion stream without changing a result"
        );
    });
}
