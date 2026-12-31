//! The detail's stamps and the counter sets.

use super::*;

/// Each set takes one counter a bank and names every read; an unknown name is refused.
#[test]
fn counter_sets_name_their_reads() {
    for (name, set, reads) in [
        ("compute", CounterSet::Compute, 4),
        ("pack", CounterSet::Pack, 4),
        ("unpack", CounterSet::Unpack, 4),
        ("noc", CounterSet::Noc, 6),
    ] {
        assert_eq!(name.parse(), Ok(set));
        let t = CounterTable::of_set(set);
        assert_eq!(t.reads().len(), reads, "{name}");
        assert_eq!(t.names().len(), reads, "{name}");
        assert_eq!(t.names()[0], "cycles");
        assert!(t.names().iter().all(|n| !n.is_empty()), "{name}");
    }
    assert_eq!(
        CounterTable::of_set(CounterSet::Compute).names()[1..],
        ["FPU busy", "math had operands", "T1 held back"]
    );
    assert!("l1".parse::<CounterSet>().unwrap_err().contains("compute"));
    // A table made from addresses has no names but the count of its reads.
    let raw = CounterTable::new(&[tt_isa::tensix::timestamper::WALL_CLOCK_L], &[]).unwrap();
    assert_eq!(raw.names(), [""]);
}

/// The two batches' role times: T0's wait, ready and pop, then T2's wait, reserved and push.
/// Tile counters at the default detail arm NC's log and nothing else of the pipeline detail's,
/// and size a replay's window by their own column; without counters the detail is as it was.
#[test]
fn counters_at_the_default_detail_add_nc_log_alone() {
    use tt_isa::dm::trace_mode::{TraceFlags, OPS};
    // The mode, and the flags but for B's sums.
    let asked = |o: &ProfileOptions| {
        let word = o.trace_word();
        (word.mode(), word.flags() - TraceFlags::TOTALS)
    };
    let counted = |detail, counters| ProfileOptions {
        detail,
        counters,
        ..ProfileOptions::default()
    };
    let table = Some(CounterTable::of_set(CounterSet::Compute));
    let ops = counted(Detail::Ops, table);
    assert_eq!(asked(&ops), (OPS, TraceFlags::NC_LOG));
    assert!(ops.logs_nc());
    assert_eq!(ops.stamp_column(), OPS_WITH_COUNTERS);
    let plain = counted(Detail::Ops, None);
    assert_eq!(asked(&plain), (OPS, TraceFlags::empty()));
    assert!(!plain.logs_nc());
    assert_eq!(plain.stamp_column(), Detail::Ops as usize);
    let pipe = counted(Detail::Pipeline, table);
    assert_eq!(
        asked(&pipe),
        (OPS, TraceFlags::CREDITS | TraceFlags::NC_LOG)
    );
    assert!(pipe.logs_nc() && counted(Detail::Pipeline, None).logs_nc());
    assert_eq!(pipe.stamp_column(), Detail::Pipeline as usize);
    for d in [Detail::Full, Detail::Release] {
        assert!(!counted(d, None).logs_nc());
        assert_eq!(counted(d, None).stamp_column(), d as usize);
    }
}
