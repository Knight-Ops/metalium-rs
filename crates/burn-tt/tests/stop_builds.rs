//! `burn_tt::stop_builds`: a process of its own, for the switch is the whole process's. No card.

/// A capture is refused while builds are stopped, before anything else is asked of it, and not after.
#[test]
fn a_capture_is_refused_by_name_while_builds_are_stopped() {
    let refused = || {
        let r = burn_tt::TracedInference::capture(&[], || panic!("nothing is run"));
        r.expect_err("a capture of no inputs").to_string()
    };
    assert!(refused().contains("at least one input"));
    burn_tt::stop_builds(true);
    assert!(refused().contains("was stopped"));
    assert!(burn_tt::may_build().is_err());
    burn_tt::stop_builds(false);
    assert!(refused().contains("at least one input"));
}
