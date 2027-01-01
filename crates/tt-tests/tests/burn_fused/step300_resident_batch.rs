//! A batch selected on the card from a resident dataset (`burn_tt::resident::ResidentSet`,
//! `docs/guide/multi-card.md`): what a traced training step reads instead of
//! having its batch written each step. Op level, on the simulator and on card 0.
//!
//! What is claimed:
//! * **A batch is the host's rows, bit for bit**: a float column (ragged width) and an int column,
//!   rows in any order, repeated.
//! * **In a trace, the index tensor is the input**: every replay's batch is the host's rows for the
//!   indices that replay was given.
//! * **Bounded**: a set over its budget is refused before anything is uploaded.
//!
//! Negative control: a replay given another step's indices returns that step's rows, which differ
//! from the expected ones, so the gate sees which rows a replay read.

use burn_tensor::TensorData;
use burn_tt::resident::ResidentSet;
use burn_tt::{InputPayload, NativeBackend, TracedInference, Tt, TtBackend, TtDevice};
use tt_tests::burn_device::{with_device, Config};

const N: usize = 300;
const W: usize = 70;
const BATCH: usize = 40;

fn data() -> (Vec<f32>, Vec<i32>) {
    let mut s: u64 = 0x5e7;
    let x = (0..N * W)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    let y = (0..N as i32).map(|i| (i * 7) % 10 - 3).collect();
    (x, y)
}

fn set<B: NativeBackend>(d: &TtDevice) -> ResidentSet<B> {
    let (x, y) = data();
    ResidentSet::upload(
        d,
        vec![TensorData::new(x, [N, W]), TensorData::new(y, [N])],
        1 << 20,
    )
    .unwrap_or_else(|e| panic!("{e}"))
}

/// Step `k`'s rows: a stride through the set, wrapping, so steps differ.
fn rows_of(k: usize) -> Vec<u32> {
    (0..BATCH).map(|i| ((k * 37 + i * 11) % N) as u32).collect()
}

fn host_rows(rows: &[u32]) -> (Vec<u32>, Vec<i32>) {
    let (x, y) = data();
    let xs = rows
        .iter()
        .flat_map(|&r| {
            x[r as usize * W..(r as usize + 1) * W]
                .iter()
                .map(|v| v.to_bits())
        })
        .collect();
    let ys = rows.iter().map(|&r| y[r as usize]).collect();
    (xs, ys)
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

#[test]
fn a_batch_is_the_hosts_rows() {
    with_device(Config::default(), |d| {
        let s = set::<TtBackend>(&d);
        assert_eq!(s.rows(), N);
        for rows in [rows_of(0), vec![5, 5, 299, 0, 17, 5], vec![299]] {
            let idx = s.indices(&rows).unwrap();
            let mut cols = s.batch(&idx).into_iter();
            let x = cols.next().unwrap().float().unwrap();
            let y = cols.next().unwrap().int().unwrap();
            let (want_x, want_y) = host_rows(&rows);
            assert_eq!(x.dims(), [rows.len(), W]);
            assert_eq!(
                bits(x.into_data().to_vec::<f32>().unwrap()),
                want_x,
                "{rows:?}"
            );
            assert_eq!(y.into_data().to_vec::<i32>().unwrap(), want_y, "{rows:?}");
        }
        assert!(s.indices(&[300]).is_err(), "a row past the set is refused");
    });
}

#[test]
fn a_trace_replays_the_rows_its_indices_name() {
    replays_its_rows::<TtBackend>();
}

#[test]
fn a_fused_trace_replays_the_rows_its_indices_name() {
    replays_its_rows::<Tt>();
}

fn replays_its_rows<B: NativeBackend>() {
    with_device(Config::default(), |d| {
        let s = set::<B>(&d);
        let idx = s.indices(&rows_of(0)).unwrap();
        let idx_p = B::int_native(idx.clone().into_primitive());
        let (trace, first) = TracedInference::capture(&[&idx_p], || {
            let mut cols = s.batch(&idx).into_iter();
            let x = cols.next().unwrap().float().unwrap();
            let y = cols.next().unwrap().int().unwrap();
            // The targets as a loss takes them: `[batch]`, reshaped on the card.
            vec![
                B::float_native(x.into_primitive().tensor()),
                B::int_native(y.reshape([BATCH]).into_primitive()),
            ]
        })
        .unwrap_or_else(|e| panic!("capturing the select: {e}"));
        let check = |out: &[burn_tt::OutputPayload], rows: &[u32]| -> bool {
            let (want_x, want_y) = host_rows(rows);
            let x: Vec<u32> = out[0]
                .as_f32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let y: Vec<i32> = out[1]
                .as_bits()
                .unwrap()
                .iter()
                .map(|&b| b as i32)
                .collect();
            x == want_x && y == want_y
        };
        assert!(check(&first, &rows_of(0)), "the capture's own run");
        for k in 1..=4 {
            let out = trace
                .run(vec![InputPayload::Bits(rows_of(k))])
                .unwrap_or_else(|e| panic!("replay {k}: {e}"));
            assert!(
                check(&out, &rows_of(k)),
                "replay {k} read its own indices' rows"
            );
            // Negative control: the step before's rows are not these.
            assert!(
                !check(&out, &rows_of(k - 1)),
                "replay {k}: another step's rows matched"
            );
        }
        // A replay given the wrong step's indices reads that step's rows.
        let out = trace.run(vec![InputPayload::Bits(rows_of(9))]).unwrap();
        assert!(check(&out, &rows_of(9)) && !check(&out, &rows_of(5)));
    });
}

#[test]
fn a_set_over_its_budget_is_refused_before_it_uploads() {
    with_device(Config::default(), |d| {
        let (x, y) = data();
        let before = burn_tt::tensor_traffic();
        let refused = <ResidentSet>::upload(
            &d,
            vec![TensorData::new(x, [N, W]), TensorData::new(y, [N])],
            1024,
        );
        let e = refused.expect_err("over budget").to_string();
        assert!(e.contains("budget"), "{e}");
        assert_eq!(
            burn_tt::tensor_traffic().uploads,
            before.uploads,
            "nothing uploaded"
        );
        // Mixed leading dimensions and other dtypes are refused too.
        let mixed = <ResidentSet>::upload(
            &d,
            vec![
                TensorData::new(vec![0f32; 4], [4, 1]),
                TensorData::new(vec![0i32; 3], [3]),
            ],
            1 << 20,
        );
        assert!(mixed.is_err());
    });
}
