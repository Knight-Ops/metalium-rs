//! An op names the programs it named before: `tt_kernels::memo::KeptPrograms` seen from a gate.

use std::collections::BTreeMap;

use tt_device::Transport;
use tt_kernels::memo;
use tt_kernels::session::{rebuilt_programs, Session};

/// `run`'s result, from its second time: refused if that stored a program whose words an earlier one had.
/// `run` ends what it starts. Its first result lives until then, so the second's GDDR is elsewhere. Kept
/// programs found the second time are built again too and compared, which refuses a key that lacks
/// something they depend on.
pub fn again<Y>(what: &str, mut run: impl FnMut() -> Y) -> Y {
    let rebuilt = || -> BTreeMap<_, _> { rebuilt_programs().into_iter().collect() };
    memo::probe_check_kept(true);
    let first = run();
    let before = rebuilt();
    let second = run();
    memo::probe_check_kept(false);
    assert_eq!(
        rebuilt(),
        before,
        "{what}: programs built again for a second run"
    );
    drop(first);
    second
}

/// [`again`] of an op of `s`.
pub fn runs_again<T: Transport, Y>(
    s: &mut Session<T>,
    what: &str,
    op: impl Fn(&mut Session<T>) -> Y,
) -> Y {
    again(what, || {
        let made = op(s);
        s.sync().expect(what);
        made
    })
}

/// How many programs `op` stores again when no cache has kept any: the control of [`runs_again`], which
/// must see them.
pub fn stored_again<T: Transport, Y>(s: &mut Session<T>, op: impl Fn(&mut Session<T>) -> Y) -> u64 {
    let run = |s: &mut Session<T>| -> u64 {
        drop(op(s));
        s.sync().expect("the op whose programs were forgotten");
        rebuilt_programs().iter().map(|&(_, n)| n).sum()
    };
    let before = run(s);
    memo::probe_forget_kept();
    run(s) - before
}
