//! The runner on programs that stand in for test binaries: `/bin/true` passes whatever it is asked, `/bin/false` fails.

use super::*;

fn test(exe: &str, package: &str, name: &str) -> Selected {
    let bin = Built {
        name: "bin".into(),
        exe: exe.into(),
        dir: std::env::temp_dir().join(package),
        of_gates: false,
    };
    Selected::new(&bin, name.into())
}

fn opts(line: &str) -> Opts {
    parse(
        &COMMAND
            .parse(line.split_whitespace().map(String::from))
            .unwrap(),
    )
    .unwrap()
}

/// Run `tests` as `line` says: each result, and the log's lines without their times and boot.
fn run(name: &str, line: &str, tests: &[Selected]) -> (Vec<(u16, String, Verdict)>, Vec<String>) {
    let dir = std::env::temp_dir().join(format!("xtask-run-{name}-{}", std::process::id()));
    for t in tests {
        std::fs::create_dir_all(&t.bin.dir).unwrap();
    }
    let (stamp, results) = run_selection(&opts(line), tests, &dir).unwrap();
    let log = std::fs::read_to_string(dir.join(format!("{stamp}.log"))).unwrap();
    assert!(results
        .iter()
        .all(|r| r.out.starts_with(dir.join("out")) && r.out.exists()));
    std::fs::remove_dir_all(&dir).unwrap();
    let log = log
        .lines()
        .map(|l| l.split(' ').skip(2).take(4).collect::<Vec<_>>().join(" "))
        .collect();
    let results = results
        .into_iter()
        .map(|r| (r.dev, r.test, r.verdict))
        .collect();
    (results, log)
}

#[test]
fn a_run_stops_at_the_first_failure_unless_told_to_go_on() {
    let tests = [
        test("/bin/true", "tt-tests", "a"),
        test("/bin/false", "tt-tests", "b"),
        test("/bin/true", "tt-tests", "c"),
    ];
    let done = |t: &str, v: Verdict| (0, format!("bin::{t}"), v);
    let (results, log) = run("stops", "", &tests);
    assert!(results == [done("a", Verdict::Pass), done("b", Verdict::Fail)]);
    assert_eq!(
        log,
        [
            "PROFILE dev",
            "dev=0 START bin::a",
            "dev=0 END bin::a PASS",
            "dev=0 START bin::b",
            "dev=0 END bin::b FAIL"
        ]
    );
    let (results, _) = run("goes-on", "--keep-going", &tests);
    assert!(results.len() == 3 && results[2] == done("c", Verdict::Pass));
}

/// Burn's own tests always open card 0, so a run on another card leaves them out.
#[test]
fn a_test_that_runs_on_card_0_only_is_not_run_for_another() {
    let tests = [
        test("/bin/true", "burn-tt-conformance", "burns"),
        test("/bin/true", "tt-tests", "ours"),
    ];
    let (results, log) = run("card1", "--device 1", &tests);
    assert!(results == [(1, "bin::ours".to_string(), Verdict::Pass)]);
    assert!(!log.iter().any(|l| l.contains("burns")), "{log:?}");
    assert_eq!(run("card0", "--device 0", &tests).0.len(), 2);
}

/// A test that passes if it holds the lock of the card it is told to use, and no other: the shell runs the script of the
/// test's name, in its package.
fn holds_its_card(name: &str) -> Selected {
    let t = test("/bin/sh", &format!("split-{}", std::process::id()), name);
    std::fs::create_dir_all(&t.bin.dir).unwrap();
    let script = "[ \"$TT_LOCK_CARD\" = \"$TT_SILICON_DEVICE\" ]\n";
    std::fs::write(t.bin.dir.join(name), script).unwrap();
    t
}

/// Every test of one card runs once, with that card's lock alone, on either card; those of both cards come after all of
/// them, with the run's own lock.
#[test]
fn a_split_run_gives_each_test_its_card() {
    let mut tests = vec![test("/bin/true", "tt-tests", "mesh_gather")];
    tests.extend((0..12).map(|i| holds_its_card(&format!("t{i}"))));
    tests.push(test("/bin/true", "burn-tt-conformance", "meshgrid"));
    let (results, log) = run("split", "--split", &tests);
    assert_eq!(results.len(), tests.len());
    assert!(results.iter().all(|r| r.2 == Verdict::Pass), "{log:?}");
    std::fs::remove_dir_all(&tests[1].bin.dir).unwrap();
    let on = |t: &str| results.iter().find(|r| r.1 == format!("bin::{t}")).unwrap();
    assert_eq!(on("meshgrid").0, 0);
    for card in [0, 1] {
        assert!(results.iter().any(|r| r.0 == card), "card {card} is idle");
    }
    assert_eq!(results.last().unwrap(), on("mesh_gather"));
    assert_eq!(
        &log[log.len() - 2..],
        [
            "dev=0 START bin::mesh_gather",
            "dev=0 END bin::mesh_gather PASS"
        ]
    );
}

/// A run that passed says so only if every selected test ran, or names what was left out.
#[test]
fn selected_tests_that_did_not_run_are_told() {
    let ours = test("/bin/true", "tt-tests", "ours");
    let burns = test("/bin/true", "burn-tt-conformance", "burns");
    let both = [ours.clone(), burns.clone()];
    let ran = |s: &Selected, verdict| Finished {
        dev: 0,
        test: s.full.clone(),
        verdict,
        secs: 1.0,
        out: PathBuf::new(),
    };
    let passed = || [ran(&ours, Verdict::Pass)];
    let all = [ran(&ours, Verdict::Pass), ran(&burns, Verdict::Pass)];
    assert_eq!(left_out(&opts("--split"), &both, &all), Ok(None));
    // On card 1 Burn's own are left out, and counted.
    let said = left_out(&opts("--device 1"), &both, &passed()).unwrap();
    assert!(said.unwrap().starts_with("1 selected tests LEFT OUT"));
    // Nowhere else is a test left out, nor is another than Burn's on card 1.
    for line in ["--split", "--split --keep-going", "--device 0"] {
        let e = left_out(&opts(line), &both, &passed()).unwrap_err();
        assert!(e.contains(r#"["bin::burns"]"#), "{line}: {e}");
    }
    assert!(left_out(&opts("--device 1"), &both, &[]).is_err());
    // After a failure the rest is not run, unless the run goes on.
    let failed = || [ran(&ours, Verdict::Fail)];
    let said = left_out(&opts("--split"), &both, &failed()).unwrap();
    assert!(said.unwrap().starts_with("1 selected tests not run"));
    assert!(left_out(&opts("--split --keep-going"), &both, &failed()).is_err());
}

/// A failure ends both cards' work and leaves out the tests of both cards, unless the run is to go on.
#[test]
fn a_split_run_stops_at_a_failure_unless_told_to_go_on() {
    let mut tests = vec![test("/bin/false", "burn-tt-conformance", "fails")];
    tests.extend((0..40).map(|i| test("/bin/false", "tt-tests", &format!("t{i}"))));
    tests.push(test("/bin/true", "tt-tests", "mesh_gather"));
    let (results, _) = run("split-stops", "--split", &tests);
    assert!(results.len() <= 2, "{} ran", results.len());
    assert!(!results.iter().any(|r| r.1.contains("mesh")));
    let (results, _) = run("split-goes-on", "--split --keep-going", &tests);
    assert_eq!(results.len(), tests.len());
}

/// The longest first by the last run's times, a test without one by the time it is allowed.
#[test]
fn a_split_selection_is_ordered_by_time_and_listed_by_card() {
    let named = |bin: &str, package: &str, name: &str| {
        let mut t = test("", package, name);
        t.bin.name = bin.into();
        Selected::new(&t.bin, t.test)
    };
    let (long, _) = LONG
        .iter()
        .find(|(t, _)| !lock::two_card(t))
        .expect("a long test of one card");
    let (bin, name) = long.split_once("::").unwrap();
    let tests = [
        named("a", "tt-tests", "short"),
        named("a", "tt-tests", "new"),
        named("a", "tt-tests", "slow"),
        named(bin, "tt-tests", name),
        named("b", "tt-tests", "on_two_cards"),
        named("tensor", "burn-tt-conformance", "meshgrid"),
    ];
    let times = [("a::short", 1.0), ("a::slow", 1e6)].map(|(t, s)| (t.to_string(), s));
    assert_eq!(
        Dealt::of(&tests, &times.into()).listing(),
        format!(
            "card 0       tensor::meshgrid\n\
             either card  a::slow\n\
             either card  {long}\n\
             either card  a::short\n\
             either card  a::new\n\
             both cards   b::on_two_cards\n"
        )
    );
}

#[test]
fn filters_order_the_selection_and_must_each_match() {
    let tests = || {
        ["a::one", "a::two", "b::one"]
            .map(|t| test("", "", t))
            .to_vec()
    };
    let order = |filters: &[&str]| {
        let filters: Vec<String> = filters
            .iter()
            .map(std::string::ToString::to_string)
            .collect();
        in_filter_order(tests(), &filters)
            .map(|s| s.into_iter().map(|s| s.test).collect::<Vec<_>>())
    };
    assert_eq!(order(&[]).unwrap(), ["a::one", "a::two", "b::one"]);
    assert_eq!(order(&["b::", "one"]).unwrap(), ["b::one", "a::one"]);
    let e = order(&["a::", "c::", "d::"]).unwrap_err();
    assert_eq!(e, r#"no test matches the filter(s) ["c::", "d::"]"#);
    assert!(in_filter_order(Vec::new(), &[]).is_err());
}

#[test]
fn a_long_tests_own_limit_holds_unless_one_is_given() {
    let (name, secs) = LONG[0];
    assert_eq!(limit(&opts(""), name), Duration::from_secs(secs.max(120)));
    assert_eq!(limit(&opts(""), "bin::other"), Duration::from_secs(120));
    let given = opts("--timeout-secs 5");
    assert_eq!(limit(&given, name), Duration::from_secs(5));
    let split = opts("--split");
    assert_eq!(limit(&split, "bin::other"), Duration::from_secs(240));
    let given = opts("--split --timeout-secs 5");
    assert_eq!(limit(&given, name), Duration::from_secs(5));
}

#[test]
fn options_become_the_run_they_ask_for() {
    let o = opts("--device 1 --filter a --filter b --profile --feature x --release");
    assert_eq!((o.devices, o.device_all), (vec![1], false));
    assert_eq!(o.filters, ["a", "b"]);
    assert_eq!(o.features, ["x", "profile"]);
    assert!(o.profile && o.release && !o.include_ignored && !o.timeout_given);
    let split = opts("--split --release");
    assert!(split.split && split.devices == [0, 1]);
    for refused in ["--split --device 0", "--split --profile"] {
        let args = refused.split(' ').map(String::from);
        assert!(parse(&COMMAND.parse(args).unwrap()).is_err(), "{refused}");
    }
    let smoke = opts("--filter a --smoke").filters;
    assert_eq!((smoke.len(), smoke[0].as_str()), (SMOKE.len() + 1, "a"));
}
