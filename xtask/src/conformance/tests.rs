//! Outcomes against the list, the list as read and written, and the flags.

use super::expected::{outcome, Outcome, CATEGORIES, SLOW};
use super::*;

fn parse_args(args: &[&str]) -> Result<Opts, String> {
    parse(&COMMAND.parse(args.iter().map(std::string::ToString::to_string))?)
}

/// A `slow` entry must pass (within its own limit): a timeout, a hang, fails the run as any
/// failure does. Every other category is a failure that passing contradicts.
#[test]
fn a_slow_test_must_still_pass() {
    use Verdict::{Fail, Pass, Timeout};
    assert!(CATEGORIES.contains(&SLOW));
    let cases = [
        (Pass, None, Outcome::Pass),
        (Fail, None, Outcome::UnexpectedFailure),
        (Timeout, None, Outcome::UnexpectedFailure),
        (Pass, Some(SLOW), Outcome::Pass),
        (Timeout, Some(SLOW), Outcome::UnexpectedFailure),
        (Fail, Some(SLOW), Outcome::UnexpectedFailure),
        (Pass, Some("timeout"), Outcome::UnexpectedPass),
        (Timeout, Some("timeout"), Outcome::ExpectedFailure),
        (Fail, Some("precision"), Outcome::ExpectedFailure),
        (Pass, Some("precision"), Outcome::UnexpectedPass),
    ];
    for (verdict, listed, want) in cases {
        assert!(
            outcome(verdict, listed) == want,
            "{verdict} listed {listed:?}"
        );
    }
}

/// A limit belongs to a `slow` group and a `slow` group has one; `--update`'s rewrite keeps it.
#[test]
fn a_slow_groups_limit_is_read_checked_and_kept() {
    let dir = std::env::temp_dir().join(format!("conformance-slow-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let file = |name: &str, text: &str| {
        let path = dir.join(name);
        fs::write(&path, text).unwrap();
        path
    };
    let group = |category: &str, limit: &str| {
        format!(
            "[[group]]\ncategory = \"{category}\"\nreason = \"r\"\n{limit}tests = [\n    \"a::b\",\n]\n"
        )
    };
    let ok = file("ok.toml", &group(SLOW, "timeout_secs = 240\n"));
    let groups = read_expected(&ok).unwrap();
    assert_eq!(groups[0].timeout_secs, Some(240));
    write_expected(&ok, &groups).unwrap();
    assert_eq!(read_expected(&ok).unwrap(), groups, "rewritten");
    for (name, text) in [
        ("no-limit.toml", group(SLOW, "")),
        (
            "limit-elsewhere.toml",
            group("timeout", "timeout_secs = 240\n"),
        ),
        ("zero.toml", group(SLOW, "timeout_secs = 0\n")),
        ("words.toml", group(SLOW, "timeout_secs = \"240\"\n")),
    ] {
        assert!(read_expected(&file(name, &text)).is_err(), "{name} read");
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn incompatible_flags_are_refused_as_before() {
    for args in [
        vec!["--exact", "--accurate"],
        vec!["--silicon", "--reference-flex"],
        vec!["--reference-flex", "--fusion"],
        vec!["--reference-flex", "--update"],
        vec!["--silicon", "--jobs", "2"],
    ] {
        assert!(parse_args(&args).is_err(), "{args:?} should be refused");
    }
}

#[test]
fn flags_select_one_lane_and_one_matmul() {
    let o = parse_args(&["--silicon", "--exact", "--fusion"]).unwrap();
    assert_eq!(o.lane, Lane::Silicon);
    assert_eq!(o.matmul, Matmul::Exact);
    assert!(o.fusion);
    assert_eq!(o.jobs, 1);
    assert_eq!(o.timeout, Duration::from_secs(600));

    let o = parse_args(&["--reference-flex"]).unwrap();
    assert_eq!(o.lane, Lane::ReferenceFlex);
    assert_eq!(o.matmul, Matmul::Default);

    let o = parse_args(&[]).unwrap();
    assert_eq!(o.lane, Lane::Sim);
    assert_eq!(o.matmul, Matmul::Default);
    assert_eq!(o.timeout, Duration::from_secs(120));
}

#[test]
fn expected_file_names_keep_every_suffix() {
    let name = |args: &[&str]| {
        expected_path(&parse_args(args).unwrap())
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(name(&[]), "expected-failures.toml");
    assert_eq!(
        name(&["--silicon", "--fusion"]),
        "expected-failures-silicon-fusion.toml"
    );
    assert_eq!(name(&["--exact"]), "expected-failures-exact.toml");
    assert_eq!(name(&["--accurate"]), "expected-failures-accurate.toml");
}

/// A run on the card needs card 0's lock before anything is built; nothing else needs one.
#[test]
fn a_run_on_the_card_needs_its_lock() {
    let check = |args: &[&str], held: Option<&str>, topology: Option<&str>| {
        let lock = CardLock {
            held: held.map(String::from),
            topology: topology.map(String::from),
        };
        check_lock(&parse_args(args).unwrap(), &lock)
    };
    let silicon = &["--silicon", "--filter", "meshgrid"];
    assert!(check(silicon, None, None)
        .unwrap_err()
        .contains("no card lock"));
    assert!(check(silicon, Some("1"), None)
        .unwrap_err()
        .contains("runs on card 0"));
    assert!(check(silicon, Some("0"), Some("tp:0,1")).is_err());
    assert!(check(silicon, Some("0"), None).is_ok());
    assert!(check(silicon, Some("all"), None).is_ok());
    assert!(check(&["--silicon", "--list"], None, None).is_ok());
    assert!(check(&[], None, None).is_ok());
    assert!(check(&["--reference-flex"], None, None).is_ok());
}

/// Each way a run can differ from the list is said, fails the run, and is put right by `--update`.
#[test]
fn a_run_is_held_against_the_list() {
    let group = |category: &str, reason: &str, tests: &[&str]| Group {
        category: category.into(),
        reason: reason.into(),
        timeout_secs: None,
        tests: tests.iter().map(std::string::ToString::to_string).collect(),
    };
    let ran = |full: &str, verdict: Verdict| Ran {
        full: full.into(),
        verdict,
        secs: 1.0,
        out: "out.txt".into(),
    };
    let bin = Built {
        name: "tensor".into(),
        exe: PathBuf::new(),
        dir: PathBuf::new(),
        of_gates: false,
    };
    let every = ["a", "b", "c", "d", "s", "left_out"].map(|t| format!("tensor::{t}"));
    let compare = |groups: &[Group], ran: &[Ran]| {
        let c = Compared::of(
            groups,
            ran,
            std::slice::from_ref(&bin),
            &every.clone().into(),
        );
        (
            c.matches(),
            c.summary(Duration::from_secs(3)),
            c.updated(groups),
        )
    };
    let groups = [
        group(
            "bug",
            "it is wrong",
            &["tensor::a", "tensor::b", "tensor::gone"],
        ),
        // Not run: a filter left the one out, and the other's binary was not built.
        group("precision", "it is near", &["tensor::left_out", "other::x"]),
        group(SLOW, "it is slow", &["tensor::s"]),
    ];
    let differs = [
        ran("tensor::a", Verdict::Fail),
        ran("tensor::b", Verdict::Pass),
        ran("tensor::c", Verdict::Timeout),
        ran("tensor::d", Verdict::Pass),
        ran("tensor::s", Verdict::Timeout),
    ];
    let (matches, summary, updated) = compare(&groups, &differs);
    assert!(!matches);
    assert_eq!(
        summary,
        "\n5 run in 3s: 1 passed, 1 failed as expected, 2 unexpected failures, 1 unexpected passes\n  \
         expected failures, bug: 1\n\
         UNEXPECTED PASS tensor::b (listed as: it is wrong); remove it from the expected-failures file\n\
         UNEXPECTED TIMEOUT tensor::c\n    output: out.txt\n\
         UNEXPECTED TIMEOUT tensor::s\n    output: out.txt\n\
         STALE ENTRY tensor::gone: no such test any more\n"
    );
    assert_eq!(
        updated,
        [
            group("bug", "it is wrong", &["tensor::a"]),
            groups[1].clone(),
            groups[2].clone(),
            group("todo", "TODO: not triaged yet", &["tensor::c"]),
        ]
    );
    // The new list fits the run but for its untriaged entry and the slow test.
    let fits = [
        ran("tensor::a", Verdict::Fail),
        ran("tensor::c", Verdict::Fail),
        ran("tensor::s", Verdict::Pass),
    ];
    let (matches, summary, _) = compare(&updated, &fits);
    assert!(
        !matches
            && summary.ends_with(
                "1 untriaged entries (category `todo`): give each a category and a reason\n"
            )
    );
    let mut triaged = updated;
    triaged[3].category = "timeout".into();
    assert!(compare(&triaged, &fits).0);
}
